"""
抽象版 MCCFR（外部采样 + 深度截断 + 价值网兜底）
=================================================
为什么这么设计：
  1. 老版 `mccfr.py` 拿 33 维观察当 key，信息集无限多 → 表爆炸。这里做抽象：
     自己 5 位（有无锯 / 信息类 镜+手机 / 治疗 烟+药 / 控制 铐 / 弹药 啤+逆变+肾）
     对手 3 档（手上道具总数 0 / 1-2 / 3+）
     公开量：双方血量、剩余实/空、已知(未知/知实/知空)、锯、双方被铐、本回合还有没有道具额度
  2. 完整对局 20+ 回合，全展开会以 1.75^k 爆炸（k=18 就 50 万节点/次）。
     所以深度截断到 D 步，叶子用 Gen5 价值网打底（深度受限求解的标准做法）。
  3. 一回合内只"展开" ITEM_BUDGET 件道具，之后的道具不展开（否则 11^k）。

    python mccfr_abs.py --iters 200000 --depth 12 --workers 8 --out runs/cfr_abs/t.pkl
    python mccfr_abs.py --eval runs/cfr_abs/t.pkl --opp expert --games 2000
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
import random
import time
from collections import defaultdict
from typing import Dict, List

from game import BuckshotGame, N_ACTIONS

I_SAW, I_GLASS, I_CIG, I_BEER, I_CUFF, I_PHONE, I_INV, I_PILL, I_ADR = range(9)
SELF, OTHER = 5, 6
MAX_DEPTH = 12          # 深度截断（叶子用价值网兜底）
ITEM_BUDGET = 2         # 一回合内最多展开两件道具


def pack(its):
    """己方 9 类道具 → 5 位。"""
    return (
        1 if its[I_SAW] else 0,
        1 if (its[I_GLASS] or its[I_PHONE]) else 0,
        1 if (its[I_CIG] or its[I_PILL]) else 0,
        1 if its[I_CUFF] else 0,
        1 if (its[I_BEER] or its[I_INV] or its[I_ADR]) else 0,
    )


def akey(g: BuckshotGame, p: int, budget: int = 1):
    opp = 1 - p
    kn = g.known[p]
    kflag = 0 if kn is None else (1 if kn else 2)
    tot = sum(g.items[opp])
    ob = 0 if tot == 0 else (1 if tot <= 2 else 2)
    return (
        g.hp[p], g.hp[opp],
        g.live_left(), g.blank_left(),
        p, kflag,
        1 if g.saw else 0,
        1 if g.cuffed[p] else 0, 1 if g.cuffed[opp] else 0,
        pack(g.items[p]), ob,
        1 if budget > 0 else 0,
    )


def bkey(g: BuckshotGame, me: int):
    """价值网缓存键（比信息集更细一点，含对手道具总量）。"""
    return (
        g.hp[0], g.hp[1], g.live_left(), g.blank_left(), g.turn,
        g.known[0], g.known[1], g.saw,
        tuple(g.items[0]), tuple(g.items[1]),
        g.cuffed[0], g.cuffed[1], me,
    )


def regret_match(regret, legal):
    s = [0.0] * N_ACTIONS
    tot = 0.0
    for a in legal:
        if regret[a] > 0:
            s[a] = regret[a]
            tot += regret[a]
    if tot > 0:
        for a in legal:
            s[a] /= tot
    else:
        u = 1.0 / len(legal)
        for a in legal:
            s[a] = u
    return s


class Table:
    __slots__ = ("regret", "strat")

    def __init__(self):
        self.regret: Dict[tuple, List[float]] = defaultdict(lambda: [0.0] * N_ACTIONS)
        self.strat: Dict[tuple, List[float]] = defaultdict(lambda: [0.0] * N_ACTIONS)

    def __len__(self):
        return len(self.regret)

    def avg(self, key, legal):
        s = self.strat.get(key)
        if not s:
            return None
        tot = sum(s)
        if tot <= 0:
            return None
        return [v / tot for v in s]


class ValueOracle:
    """叶子价值：Gen5 价值头（带缓存），没有权重就用解析式兜底。"""

    def __init__(self, path=None):
        self.net = None
        self.cache = {}
        self.hits = 0
        self.miss = 0
        if path and os.path.exists(path):
            from agent import ActorCritic
            self.net = ActorCritic.load(path)
            self.net.eval()

    def value(self, g: BuckshotGame, me: int) -> float:
        k = bkey(g, me)
        v = self.cache.get(k)
        if v is None:
            self.miss += 1
            v = self._compute(g, me)
            if len(self.cache) > 400000:
                self.cache.clear()
            self.cache[k] = v
        else:
            self.hits += 1
        return v

    def _compute(self, g: BuckshotGame, me: int) -> float:
        if self.net is not None:
            try:
                return max(-1.0, min(1.0, float(self.net.value_of(g.observe(me)))))
            except Exception:
                pass
        opp = 1 - me
        alive = g.live_left()
        blank = g.blank_left()
        p_live = alive / max(alive + blank, 1)
        h = (g.hp[me] - g.hp[opp]) / 3.0
        me_has_gun = 1.0 if g.turn == me else 0.0
        return max(-1.0, min(1.0, 0.55 * (2.0 / (1.0 + math.exp(-h)) - 1.0)))


def walk(g: BuckshotGame, me: int, table: Table, rng: random.Random,
         reach_opp: float, depth: int, budget: int, oracle: ValueOracle) -> float:
    if g.done:
        if g.winner in (-1, None):
            return 0.0
        return 1.0 if g.winner == me else -1.0
    if depth <= 0:
        return oracle.value(g, me)

    p = g.turn
    key = akey(g, p, budget)
    legal = g.legal_actions(p)
    enum = legal if budget > 0 else [a for a in legal if a in (SELF, OTHER)]
    sigma = regret_match(table.regret[key], enum)

    if p == me:
        util = [0.0] * N_ACTIONS
        node = 0.0
        for a in enum:
            snap = g.snapshot()
            g.step(a)
            nb = budget - 1 if g.turn == p else ITEM_BUDGET
            util[a] = walk(g, me, table, rng, reach_opp, depth - 1, nb, oracle)
            g.restore(snap)
            node += sigma[a] * util[a]
        r = table.regret[key]
        ss = table.strat[key]
        for a in enum:
            r[a] += reach_opp * (util[a] - node)
            ss[a] += sigma[a]
        for a in enum:          # CFR+ 截负
            if r[a] < 0:
                r[a] = 0.0
        return node

    # 对手节点：按策略采样一个动作，不动他的后悔值
    u = rng.random()
    acc = 0.0
    chosen = enum[-1]
    for a in enum:
        acc += sigma[a]
        if u <= acc:
            chosen = a
            break
    snap = g.snapshot()
    g.step(chosen)
    nb = budget - 1 if g.turn == p else ITEM_BUDGET
    v = walk(g, me, table, rng, reach_opp * sigma[chosen], depth - 1, nb, oracle)
    g.restore(snap)
    return v


def train(iters, seed, out, log_every=2000, depth=MAX_DEPTH, boot=None):
    rng = random.Random(seed)
    table = Table()
    oracle = ValueOracle(boot)
    t0 = time.time()
    for it in range(1, iters + 1):
        for me in (0, 1):
            g = BuckshotGame(rng=rng)
            walk(g, me, table, rng, 1.0, depth, ITEM_BUDGET, oracle)
        if it % log_every == 0:
            el = time.time() - t0
            print(f"{it:>7} 迭代  信息集 {len(table):>7,}  {el:>6.0f}s  "
                  f"{it/el:>6.1f} 次/秒  叶子命中 {oracle.hits/(oracle.hits+oracle.miss+1e-9):.0%}",
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"regret": dict(table.regret), "strat": dict(table.strat),
                     "iters": iters, "seed": seed, "depth": depth}, f)
    print(f"信息集 {len(table):,} → {out}（{os.path.getsize(out)/1e6:.1f} MB）", flush=True)
    return table


def merge(paths, out):
    """多进程各自训练后按后悔值相加合并（近似等价于并行 MCCFR）。"""
    R: Dict[tuple, List[float]] = defaultdict(lambda: [0.0] * N_ACTIONS)
    S: Dict[tuple, List[float]] = defaultdict(lambda: [0.0] * N_ACTIONS)
    iters = 0
    for p in paths:
        with open(p, "rb") as f:
            d = pickle.load(f)
        iters += d.get("iters", 0)
        for k, v in d["regret"].items():
            row = R[k]
            for i in range(N_ACTIONS):
                row[i] += v[i]
        for k, v in d["strat"].items():
            row = S[k]
            for i in range(N_ACTIONS):
                row[i] += v[i]
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"regret": dict(R), "strat": dict(S), "iters": iters}, f)
    print(f"合并 {len(paths)} 份 → {out}：信息集 {len(R):,}，累计迭代 {iters:,}，"
          f"{os.path.getsize(out)/1e6:.1f} MB", flush=True)


class TableAgent:
    def __init__(self, table, sample=False):
        self.t = table
        self.sample = sample
        self._p = None
        self._used = 0

    def act(self, g, p, rng):
        if p != self._p:
            self._p = p
            self._used = 0
        budget = max(0, ITEM_BUDGET - self._used)
        legal = g.legal_actions(p)
        enum = legal if budget > 0 else [a for a in legal if a in (SELF, OTHER)]
        pr = self.t.avg(akey(g, p, budget), enum)
        if pr is None:
            a = rng.choice(enum)
        elif not self.sample:
            a = max(enum, key=lambda x: pr[x])
        else:
            u = rng.random()
            acc = 0.0
            a = enum[-1]
            for x in enum:
                acc += pr[x]
                if u <= acc:
                    a = x
                    break
        if a not in (SELF, OTHER):
            self._used += 1
        return a


def load(path):
    with open(path, "rb") as f:
        d = pickle.load(f)
    t = Table()
    t.regret.update(d["regret"])
    t.strat.update(d["strat"])
    return t


def evaluate(path, opp, games, seed, sample):
    import _bench
    table = load(path)
    A = TableAgent(table, sample)
    B, _ = _bench.make_agent(opp)
    rng = random.Random(seed)
    wins = 0
    for i in range(games):
        seat = i % 2
        g = BuckshotGame(rng=rng)
        guard = 0
        while not g.done and guard < 800:
            guard += 1
            t = g.turn
            a = (A if t == seat else B).act(g, t, rng)
            g.step(int(a))
        if g.winner == seat:
            wins += 1
    wr = wins / games
    ci = 1.96 * math.sqrt(max(wr * (1 - wr), 1e-9) / games)
    print(f"MCCFR({os.path.basename(path)}) vs {opp}：{wr:.3f} ±{ci*100:.1f}pp（{games} 局）")
    return wr


def _worker(args):
    iters, seed, out, depth, boot = args
    train(iters, seed, out, log_every=max(1, iters // 4), depth=depth, boot=boot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/cfr_abs/table.pkl")
    ap.add_argument("--log-every", type=int, default=2000)
    ap.add_argument("--depth", type=int, default=MAX_DEPTH)
    ap.add_argument("--boot", default="runs/big4/agent.pt")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--eval")
    ap.add_argument("--opp", default="expert")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--merge", nargs="*")
    args = ap.parse_args()

    if args.merge:
        merge(args.merge, args.out)
        return
    if args.eval:
        evaluate(args.eval, args.opp, args.games, 20261208, bool(args.sample))
        return

    if args.workers <= 1:
        train(args.iters, args.seed, args.out, args.log_every, args.depth, args.boot)
        return

    import multiprocessing as mp
    os.environ.setdefault("OMP_NUM_THREADS", "1")   # 每进程单线程，避免 8 进程互相抢核
    base = os.path.splitext(args.out)[0]
    jobs = [(args.iters, args.seed + i, f"{base}.w{i}.pkl", args.depth, args.boot)
            for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(_worker, jobs)
    merge(parts, args.out)


if __name__ == "__main__":
    main()
