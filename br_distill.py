"""
把 exploiter 蒸馏回网络（ExIt 的一步：搜索 → 策略 → 再当对手）
===============================================================
为什么这么做：`br_exploit.py` 证明现役 AI 能被"带对手模型的两层搜索"打到
0.865——搜索本身很强，只是慢。把它的决策当示范数据，监督训回原来那个
5.7 万参数的骨架，就能既快又强。

流程：
    1. 让 BR(depth2,k8) 分别对 anchor03 / feat41 各打一批局，记录它每次看到
       的 obs 和它选的动作（只记它自己座位的决策）；
    2. 从现役权重热启动，交叉熵训到能复现这些决策；
    3. 用标准评测台量 vs 规则专家、vs 现役。

用法：
    python br_distill.py gen --games 2000 --out runs/brdata.pt
    python br_distill.py fit --data runs/brdata.pt --epochs 30 --out runs/brbc
"""

from __future__ import annotations

import argparse
import os
import random
import time

import torch
import torch.nn.functional as F

from agent import ActorCritic, pad_scalar
from br_exploit import BrAgent, _net_action
from game import BuckshotGame


def gen(games: int, out: str, seed: int = 777):
    rng = random.Random(seed)
    opps = ["runs/anchor03/agent.pt", "runs/feat41/ckpt_300001.pt"]
    nets = {p: ActorCritic.load(p) for p in opps}
    me_net = nets["runs/anchor03/agent.pt"]

    O, M, A = [], [], []
    t0 = time.time()
    for i in range(games):
        op = opps[i % len(opps)]
        opp = nets[op]
        br = BrAgent(opp, me_net, depth=2, k=8)
        seat = i % 2
        g = BuckshotGame(rng=rng)
        guard = 0
        while not g.done and guard < 800:
            guard += 1
            p = g.turn
            if p == seat:
                act = br.act(g, p, rng)
                O.append(g.observe(p))
                M.append(g.action_mask(p))
                A.append(int(act))
            else:
                act = _net_action(opp, g, p)
            g.step(int(act))
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{games}  样本 {len(A):,}  {time.time()-t0:.0f}s", flush=True)

    torch.save({"obs": torch.tensor(O, dtype=torch.float32),
                "mask": torch.tensor(M, dtype=torch.bool),
                "act": torch.tensor(A, dtype=torch.long)}, out)
    print(f"样本 {len(A):,} → {out}")


def fit(data: str, out: str, epochs: int, lr: float, init: str):
    d = torch.load(data, weights_only=False)
    O, M, A = d["obs"], d["mask"], d["act"]
    print(f"数据 {O.shape[0]:,} 条  obs_dim={O.shape[1]}")

    net = ActorCritic(hidden=96, depth=0, dropout=0.0, use_gru=False)
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        net.load_state_dict(pad_scalar(ck["state_dict"]), strict=False)
        print(f"从 {init} 热启动")
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    n = O.shape[0]
    bs = 512
    for ep in range(epochs):
        perm = torch.randperm(n)
        tot, correct = 0.0, 0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            logits, _ = net(O[idx])
            logits = logits.masked_fill(~M[idx], -1e9)
            loss = F.cross_entropy(logits, A[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.item()) * len(idx)
            correct += int((logits.argmax(-1) == A[idx]).sum())
        print(f"  epoch {ep+1:>2}  CE {tot/n:.4f}  复现率 {correct/n:.3f}", flush=True)

    os.makedirs(out, exist_ok=True)
    net.save(os.path.join(out, "agent.pt"),
             {"obs_dim": O.shape[1], "n_actions": 11, "hidden": 96, "depth": 0,
              "gru": 32, "dropout": 0.0, "use_gru": False, "episodes": 0,
              "note": "BR 蒸馏"})
    print(f"→ {out}/agent.pt")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("gen")
    a1.add_argument("--games", type=int, default=2000)
    a1.add_argument("--out", default="runs/brdata.pt")
    a2 = sub.add_parser("fit")
    a2.add_argument("--data", default="runs/brdata.pt")
    a2.add_argument("--epochs", type=int, default=30)
    a2.add_argument("--lr", type=float, default=1e-3)
    a2.add_argument("--init", default="runs/anchor03/agent.pt")
    a2.add_argument("--out", default="runs/brbc")
    a = ap.parse_args()

    if a.cmd == "gen":
        gen(a.games, a.out)
    else:
        fit(a.data, a.out, a.epochs, a.lr, a.init)


if __name__ == "__main__":
    main()
