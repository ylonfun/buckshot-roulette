"""
MCCFR：用蒙特卡洛反事实后悔最小化求解近似纳什均衡
====================================================

为什么需要它
------------
A2C 自博弈只有一个策略，它在零和游戏里会陷入"这一代克上一代"的循环，
不保证收敛到纳什。CFR 系列算法是唯一有收敛保证的路线。

这里用 **外部采样 MCCFR**：
  - 轮到"被更新的玩家"时，展开他的所有合法动作，算精确反事实值
  - 轮到对手时，按当前策略采样一个动作
  - 每轮对两个玩家各遍历一次

信息集用 observe() 返回的 33 维原始观察直接量化为 33 字节，不做任何额外抽象——
这样表里的一条就是"这个局面下该怎么打"，可以用十六进制 key 反查。

用法：
    python mccfr.py --iters 200000 --out runs/cfr/table.pkl
    python mccfr.py --iters 200000 --eval      # 跑完立刻和启发式、A2C 对打
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import time
from collections import defaultdict
from typing import Dict, List

from game import BuckshotGame, N_ACTIONS


def info_key(game: BuckshotGame, p: int) -> bytes:
    """把观察量化成 bytes。观察值域是 -1..7，+1 后压进一个字节。"""
    return bytes(int(round(v)) + 1 for v in game.observe(p))


def regret_match(regret: List[float], legal: List[int]) -> List[float]:
    """后悔匹配：正后悔按比例转成概率，全非正则均匀。"""
    s = [0.0] * N_ACTIONS
    total = 0.0
    for a in legal:
        if regret[a] > 0:
            s[a] = regret[a]
            total += regret[a]
    if total > 0:
        for a in legal:
            s[a] /= total
    else:
        u = 1.0 / len(legal)
        for a in legal:
            s[a] = u
    return s


class CFRTable:
    def __init__(self):
        self.regret: Dict[bytes, List[float]] = {}
        self.strategy: Dict[bytes, List[float]] = {}

    def get(self, key: bytes):
        r = self.regret.get(key)
        if r is None:
            r = [0.0] * N_ACTIONS
            s = [0.0] * N_ACTIONS
            self.regret[key] = r
            self.strategy[key] = s
        return r, self.strategy[key]

    def __len__(self):
        return len(self.regret)


def cfr(game: BuckshotGame, p_upd: int, table: CFRTable, rng: random.Random) -> float:
    """返回以 p_upd 视角的效用（终局 ±1，平局 0）。"""
    if game.done:
        if game.winner is None or game.winner == -1:
            return 0.0
        return 1.0 if game.winner == p_upd else -1.0

    p = game.turn
    key = info_key(game, p)
    regret, strat_sum = table.get(key)
    legal = game.legal_actions(p)
    sigma = regret_match(regret, legal)

    if p == p_upd:
        util = [0.0] * N_ACTIONS
        node = 0.0
        for a in legal:
            snap = game.snapshot()
            game.step(a)
            util[a] = cfr(game, p_upd, table, rng)
            game.restore(snap)
            node += sigma[a] * util[a]
        for a in legal:
            regret[a] += util[a] - node
            strat_sum[a] += sigma[a]
        return node

    # 对手节点：按策略采样
    r = rng.random()
    acc = 0.0
    chosen = legal[-1]
    for a in legal:
        acc += sigma[a]
        if r <= acc:
            chosen = a
            break
    snap = game.snapshot()
    game.step(chosen)
    v = cfr(game, p_upd, table, rng)
    game.restore(snap)
    return v


def average_strategy(table: CFRTable, key: bytes) -> List[float]:
    s = table.strategy.get(key)
    if not s:
        return [0.0] * N_ACTIONS
    total = sum(s)
    if total <= 0:
        return [0.0] * N_ACTIONS
    return [v / total for v in s]


def act_with_table(game: BuckshotGame, p: int, table: CFRTable,
                   rng: random.Random, greedy: bool = True) -> int:
    legal = game.legal_actions(p)
    probs = average_strategy(table, info_key(game, p))
    if sum(probs) <= 0:
        return rng.choice(legal)
    if greedy:
        return max(legal, key=lambda a: probs[a])
    r = rng.random()
    acc = 0.0
    for a in legal:
        acc += probs[a]
        if r <= acc:
            return a
    return legal[-1]


def train(iters: int, seed: int, out: str, log_every: int = 20000) -> CFRTable:
    rng = random.Random(seed)
    table = CFRTable()
    t0 = time.time()

    for it in range(1, iters + 1):
        # 每次迭代重新发一局牌（这是"采样"的一部分），两个玩家各遍历一次
        for p_upd in (0, 1):
            game = BuckshotGame(rng=rng)
            cfr(game, p_upd, table, rng)

        if it % log_every == 0:
            el = time.time() - t0
            print(f"{it:>8} 迭代  信息集 {len(table):>9,}  {el:>7.0f}s  "
                  f"{it/el:>6.1f} 次/秒", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    payload = {
        "regret": {k: v for k, v in table.regret.items()},
        "strategy": table.strategy,
        "iters": iters,
        "seed": seed,
    }
    with open(out, "wb") as f:
        pickle.dump(payload, f, protocol=4)
    print(f"信息集 {len(table):,} → {out}（{os.path.getsize(out)/1e6:.1f} MB）")
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/cfr/table.pkl")
    ap.add_argument("--log-every", type=int, default=20000)
    args = ap.parse_args()
    train(args.iters, args.seed, args.out, args.log_every)


if __name__ == "__main__":
    main()
