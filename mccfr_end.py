"""
只解"最后几发"的均衡：根采样 MCCFR（含道具）
====================================================
为什么缩小到末段：
  整局抽象后信息集约 40 万，8 进程 0.5 次/秒，每个信息集一辈子只被访问 0.004 次，
  根本不可能收敛。末段（剩 ≤3 发）树浅、决策少，同样抽象下信息集只剩几万，
  可以真收敛。而 Gen5 亏得最狠的正是末段（003：末段平均亏 3.6pp）。

  python mccfr_end.py --roots 8000 --iters 20000 --workers 8
  python _tabbench.py --tab runs/cfr_end/t.pkl --endgame 3   # 带末段接管的评测
"""
from __future__ import annotations

import argparse
import os
import pickle
import random
import time

import mccfr_abs as M
from game import BuckshotGame

REMAIN = 3          # 剩余发数 ≤ 这个值时进入"末段"
SELF, OTHER = 5, 6


def gen_roots(n, seed):
    """用 Gen5 自对弈采末段局面。"""
    import _bench
    A, _ = _bench.make_agent("runs/big4/agent.pt")
    B, _ = _bench.make_agent("runs/big4/agent.pt")
    rng = random.Random(seed)
    roots = []
    games = 0
    while len(roots) < n and games < n * 40:
        games += 1
        g = BuckshotGame(rng=rng)
        guard = 0
        while not g.done and guard < 800:
            guard += 1
            if 0 < g.remaining <= REMAIN and sum(g.items[0]) + sum(g.items[1]) > 0:
                if rng.random() < 0.5:
                    roots.append(g.snapshot())
                if len(roots) >= n:
                    break
            t = g.turn
            a = (A if t == 0 else B).act(g, t, rng)
            g.step(int(a))
    return roots


def train(roots, iters, seed, out, depth, boot, log_every=500):
    rng = random.Random(seed)
    table = M.Table()
    oracle = M.ValueOracle(boot)
    probe = BuckshotGame(rng=random.Random(0))
    t0 = time.time()
    for it in range(1, iters + 1):
        snap = roots[rng.randrange(len(roots))]
        probe.restore(snap)
        me = probe.turn
        M.walk(probe, me, table, rng, 1.0, depth, M.ITEM_BUDGET, oracle)
        probe.restore(snap)
        M.walk(probe, 1 - me, table, rng, 1.0, depth, M.ITEM_BUDGET, oracle)
        if it % log_every == 0:
            el = time.time() - t0
            print(f"{it:>7} 迭代  信息集 {len(table):>7,}  {el:>6.0f}s  "
                  f"{it/el:>7.1f} 次/秒", flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "wb") as f:
                pickle.dump({"regret": dict(table.regret), "strat": dict(table.strat),
                             "iters": it, "remain": REMAIN}, f)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"regret": dict(table.regret), "strat": dict(table.strat),
                     "iters": iters, "remain": REMAIN}, f)
    print(f"信息集 {len(table):,} → {out}（{os.path.getsize(out)/1e6:.1f} MB）", flush=True)
    return table


class EndTableAgent:
    """非末段交给 net，末段交给表。"""

    def __init__(self, inner, table):
        self.inner = inner
        self.tab = M.TableAgent(table)
        self.n_tab = 0

    def act(self, g, p, rng):
        if 0 < g.remaining <= REMAIN and g.remaining < 7:
            self.n_tab += 1
            return self.tab.act(g, p, rng)
        return self.inner.act(g, p, rng)


def _worker(a):
    roots, iters, seed, out, depth, boot = a
    train(roots, iters, seed, out, depth, boot)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=8000)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--boot", default="runs/big4/agent.pt")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="runs/cfr_end/t.pkl")
    ap.add_argument("--reuse-roots", default="runs/cfr_end/roots.pkl")
    args = ap.parse_args()

    if args.reuse_roots and os.path.exists(args.reuse_roots):
        with open(args.reuse_roots, "rb") as f:
            roots = pickle.load(f)
        print(f"复用根局面 {len(roots)} 个", flush=True)
    else:
        roots = gen_roots(args.roots, 7)
        os.makedirs(os.path.dirname(os.path.abspath(args.reuse_roots)), exist_ok=True)
        with open(args.reuse_roots, "wb") as f:
            pickle.dump(roots, f)
        print(f"生成根局面 {len(roots)} 个", flush=True)

    base = os.path.splitext(args.out)[0]
    if args.workers <= 1:
        train(roots, args.iters, 0, args.out, args.depth, args.boot)
        return
    import multiprocessing as mp
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    jobs = [(roots, args.iters, 100 + i, f"{base}.w{i}.pkl", args.depth, args.boot)
            for i in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(_worker, jobs)
    M.merge(parts, args.out)


if __name__ == "__main__":
    main()
