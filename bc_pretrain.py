"""行为克隆预训练：让规则打法当老师，先把"该怎么打"塞进网络。

为什么要这一步
--------------
自博弈从零开始时，双方都不会"空弹打自己"这类收益动作，没有选择压力去淘汰
这个缺陷；A2C 的稀疏终局奖励又让早期采样极稀，一旦 SELF 概率被压到 0 就
再也采不回来（策略死锁）。实测：已知下一发为空弹 700 次，网络选择 SELF 0 次。

规则打法天生就会这些，所以先用它生成示范做监督学习，把先验直接灌进去，
再拿这个权重去自博弈微调——比从随机初始化硬啃要靠谱得多。

用法：
    python bc_pretrain.py --games 6000 --epochs 8 --out runs/bc_init
"""

from __future__ import annotations

import argparse
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from _me_vs_ai import my_act
from agent import ActorCritic, param_count
from game import BuckshotGame, N_ACTIONS, OBS_DIM
from opponents import OPPONENTS


def gen_data(games: int, rng: random.Random, mix_heur: float = 0.5):
    """用规则打法生成示范。

    mix_heur 比例的局让规则对启发式（对手更强，示范更有信息量），
    其余是规则对规则；两种局面下只记录规则一侧的动作。
    """
    O, M, A, R = [], [], [], []
    heur = OPPONENTS["heuristic"]
    for i in range(games):
        use_heur = rng.random() < mix_heur
        rule_seat = i % 2 if use_heur else -1
        g = BuckshotGame(rng=rng)
        rec = {0: [], 1: []}
        while not g.done:
            p = g.turn
            o = g.observe(p)
            m = g.action_mask(p)
            if use_heur and p != rule_seat:
                a = heur(g, p, rng)
            else:
                a = my_act(g, p, rng)
            rec[p].append((o, m, int(a)))
            g.step(int(a))

        for p in (0, 1):
            if use_heur and p != rule_seat:
                continue
            if g.winner == -1:
                r = 0.0
            else:
                r = 1.0 if g.winner == p else -1.0
            for o, m, a in rec[p]:
                O.append(o)
                M.append(m)
                A.append(a)
                R.append(r)
    return (
        torch.tensor(O, dtype=torch.float32),
        torch.tensor(M, dtype=torch.bool),
        torch.tensor(A, dtype=torch.long),
        torch.tensor(R, dtype=torch.float32),
    )


@torch.no_grad()
def evaluate(net, opp_name: str, n_games: int, rng: random.Random) -> float:
    opp = OPPONENTS[opp_name]
    score = 0.0
    for i in range(n_games):
        seat = i % 2
        g = BuckshotGame(rng=rng)
        while not g.done:
            p = g.turn
            if p == seat:
                a, _, _ = net.act(g.observe(p), g.action_mask(p), greedy=True)
            else:
                a = opp(g, p, rng)
            g.step(int(a))
        if g.winner == seat:
            score += 1.0
        elif g.winner == -1:
            score += 0.5
    return score / n_games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--gru", type=int, default=32)
    ap.add_argument("--mix-heur", type=float, default=0.5)
    ap.add_argument("--self-weight", type=float, default=1.0,
                    help="交叉熵里 SELF 动作的权重。SELF 在示范中占比低，"
                         "不加权会被大量 OTHER 淹没（实测只学到 0.9%）")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--out", type=str, default="runs/bc_init")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)

    t0 = time.time()
    print(f"生成 {args.games} 局示范（规则打法为老师）...", flush=True)
    O, M, A, R = gen_data(args.games, rng, args.mix_heur)
    n = O.shape[0]
    print(f"  样本 {n:,} 条，耗时 {time.time()-t0:.0f}s", flush=True)

    net = ActorCritic(hidden=args.hidden, gru=args.gru, depth=0,
                      dropout=0.0, use_gru=False)
    print(f"参数量 {param_count(net):,}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-5)

    idx = torch.arange(n)
    cw = torch.ones(N_ACTIONS)
    cw[5] = args.self_weight          # SELF
    cw[6] = 1.0 if args.self_weight == 1.0 else 2.0   # OTHER 与 SELF 成对出现
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = idx[torch.randperm(n)]
        tot_ce = tot_v = 0.0
        nb = 0
        for s in range(0, n, args.batch):
            b = perm[s:s + args.batch]
            obs, mask, act, ret = O[b], M[b], A[b], R[b]
            logits, v = net(obs)
            logits = logits.masked_fill(~mask, -1e9)
            ce = F.cross_entropy(logits, act, weight=cw)
            vl = F.mse_loss(v, ret)
            loss = ce + args.vf_coef * vl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot_ce += float(ce.item())
            tot_v += float(vl.item())
            nb += 1
        net.eval()
        wr_r = evaluate(net, "random", 300, rng)
        wr_h = evaluate(net, "heuristic", 600, rng)
        print(f"epoch {ep}: CE {tot_ce/nb:.4f}  V-MSE {tot_v/nb:.4f}  "
              f"vs随机 {wr_r:.3f}  vs启发式 {wr_h:.3f}", flush=True)

    # 只监督学习下的自评：和老师（规则）直接对打，看模仿得像不像
    net.eval()
    wins = 0
    N = 300
    with torch.no_grad():
        for i in range(N):
            seat = i % 2
            g = BuckshotGame(rng=rng)
            while not g.done:
                p = g.turn
                if p == seat:
                    a, _, _ = net.act(g.observe(p), g.action_mask(p), greedy=True)
                else:
                    a = my_act(g, p, rng)
                g.step(int(a))
            if g.winner == seat:
                wins += 1
    print(f"BC 网络 vs 规则老师：{wins/N:.3f}（N={N}）", flush=True)

    meta = {"obs_dim": OBS_DIM, "n_actions": N_ACTIONS,
            "hidden": args.hidden, "gru": args.gru, "depth": 0,
            "dropout": 0.0, "use_gru": False,
            "stage": "bc", "games": args.games, "epochs": args.epochs}
    net.save(os.path.join(args.out, "agent.pt"), meta)
    print(f"模型 → {os.path.join(args.out, 'agent.pt')}")


if __name__ == "__main__":
    main()
