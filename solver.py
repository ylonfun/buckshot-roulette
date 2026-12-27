"""
精确期望搜索（"数学最优规则"的可执行版本）
==========================================

这个游戏没法像 21 点那样算出一张全局最优表，因为对手会回应，只有纳什均衡。
但在**单个决策点**上，期望是可以精确算的：

    给定我已知的弹仓信息（剩余 L 实 B 空 + 放大镜/手机看到的位置）
    → 枚举所有可能的弹仓排列（最多 C(7,3)=35 种，等概率）
    → 每个动作在每个排列下推进一步
    → 用训练好的网络估"这一步之后值多少"
    → 取加权期望最大的动作

这就是一步前瞻 + 网络估值（AlphaZero 的最简版）。它不做任何近似假设：
弹仓不确定性是枚举出来的，不是拍脑袋估的。

用法：
    python solver.py --model runs/lean-gru/agent.pt --games 1000
"""

from __future__ import annotations

import argparse
import random
from itertools import combinations
from typing import List, Optional

from agent import ActorCritic
from game import BuckshotGame
from opponents import OPPONENTS


def possible_shells(game: BuckshotGame, p: int):
    """枚举 p 视角下可能的弹仓排列（只针对 idx 之后的部分）。"""
    idx = game.idx
    n = len(game.shells)
    known = {}
    for i in range(idx, n):
        if i in game.phone[p]:
            known[i] = game.phone[p][i]
    if game.known[p] is not None and idx < n:
        known[idx] = game.known[p]

    unknown = [i for i in range(idx, n) if i not in known]
    live_known = sum(1 for v in known.values() if v)
    live_unknown = game.live_left() - live_known
    if live_unknown < 0 or live_unknown > len(unknown):
        # 信息不一致（不该发生），退化成"全部未知"
        unknown = list(range(idx, n))
        known = {}
        live_unknown = game.live_left()

    for combo in combinations(unknown, live_unknown):
        shells = list(game.shells)
        s = set(combo)
        for i in unknown:
            shells[i] = i in s
        for i, v in known.items():
            shells[i] = v
        yield shells


def eval_state(game: BuckshotGame, p: int, net: ActorCritic) -> float:
    """从 p 的视角评估当前状态。终局直接 ±1。"""
    if game.done:
        if game.winner is None or game.winner == -1:
            return 0.0
        return 1.0 if game.winner == p else -1.0
    q = game.turn
    v = net.value_of(game.observe(q))
    return v if q == p else -v


def best_action(game: BuckshotGame, p: int, net: ActorCritic,
                minimum: bool = False) -> int:
    """一步精确期望：枚举弹仓排列，取期望效用最大的动作。"""
    legal = game.legal_actions(p)
    if len(legal) == 1:
        return legal[0]

    shells_list = list(possible_shells(game, p))
    if not shells_list:
        shells_list = [list(game.shells)]
    w = 1.0 / len(shells_list)

    best_a, best_v = legal[0], -1e9
    for a in legal:
        total = 0.0
        for shells in shells_list:
            snap = game.snapshot()
            game.shells = list(shells)
            try:
                game.step(a)
                total += eval_state(game, p, net)
            except (ValueError, RuntimeError):
                total += -1.0
            finally:
                game.restore(snap)
        v = total * w
        if (v < best_v) if minimum else (v > best_v):
            best_v, best_a = v, a
    return best_a


def play(model_path: str, opp_name: str, games: int, seed: int = 0,
         solver: bool = True) -> dict:
    net = ActorCritic.load(model_path)
    opp = OPPONENTS[opp_name]
    rng = random.Random(seed)

    wins = 0
    steps = 0
    for i in range(games):
        seat = i % 2
        game = BuckshotGame(rng=rng)
        guard = 0
        while not game.done and guard < 800:
            guard += 1
            p = game.turn
            if p == seat:
                a = best_action(game, p, net) if solver else \
                    net.act(game.observe(p), game.action_mask(p), greedy=True)[0]
            else:
                a = opp(game, p, rng)
            game.step(a)
        if game.winner == seat:
            wins += 1
        elif game.winner == -1:
            wins += 0.5
        steps += game.steps

    return {"胜率": round(wins / games, 3), "局数": games,
            "平均步数": round(steps / games, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="runs/lean-gru/agent.pt")
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"模型 {args.model}")
    print("搜索版 vs 启发式 :", play(args.model, "heuristic", args.games, args.seed, True))
    print("纯网络 vs 启发式 :", play(args.model, "heuristic", args.games, args.seed, False))


if __name__ == "__main__":
    main()
