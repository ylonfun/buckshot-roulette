"""
代际对抗训练
============
把「上一代模型」冻结成对手，让新一代去打赢它，一代代往上迭代。

和 train.py 的自博弈不同：自博弈是同一个人左右手互搏，容易陷入红皇后效应
（双方一起变强但胜率原地打转）；代际训练有明确的历史基准，能看出「真的变强了没有」。

每一代：
  1. 从上一代权重热启动（不是从零开始，否则 3000 局学不出来）
  2. 对手从「历史各代 + 启发式」里抽，启发式占 25%，防止只针对上一代过拟合
  3. 打完后评估 vs 启发式、vs 第一代，两个数字都涨才算真进步

用法：
    python evolve.py --gens 4 --episodes 3000 --init runs/selfplay-20k/agent.pt --out runs/evolve

输出：
    runs/evolve/gen_1.pt ... gen_N.pt    每一代权重
    runs/evolve/evolution.csv            每代的评估记录
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from agent import ActorCritic
from game import BuckshotGame, OBS_DIM, N_ACTIONS
from opponents import OPPONENTS


# ----------------------------------------------------------------------
# 一局：net 坐一边，对手从池子里抽
# ----------------------------------------------------------------------
def play_vs(net: ActorCritic, pool: List, rng: random.Random, heur_ratio: float):
    game = BuckshotGame(rng=rng)
    seat = rng.randint(0, 1)
    opp = OPPONENTS["heuristic"] if rng.random() < heur_ratio else rng.choice(pool)

    traj = {"obs": [], "mask": [], "act": []}

    while not game.done:
        p = game.turn
        obs = game.observe(p)
        mask = game.action_mask(p)

        if p == seat:
            a, _, _ = net.act(obs, mask)          # 训练要采样
            traj["obs"].append(obs)
            traj["mask"].append(mask)
            traj["act"].append(a)
        else:
            if isinstance(opp, ActorCritic):
                a, _, _ = opp.act(obs, mask)      # 冻结的旧代，同样采样，保持多样性
            else:
                a = opp(game, p, rng)
        game.step(a)

    return game, traj, seat


def build_batch(traj: Dict, game: BuckshotGame, seat: int, gamma: float, device: str):
    T = len(traj["act"])
    if T == 0:
        return None
    if game.winner == -1:
        r = 0.0
    else:
        r = 1.0 if game.winner == seat else -1.0

    ret = [r * (gamma ** (T - 1 - t)) for t in range(T)]
    return (
        torch.tensor(traj["obs"], dtype=torch.float32, device=device),
        torch.tensor(traj["mask"], dtype=torch.bool, device=device),
        torch.tensor(traj["act"], dtype=torch.long, device=device),
        torch.tensor(ret, dtype=torch.float32, device=device),
    )


def update(net, opt, batch, gamma, ent_coef, vf_coef):
    obs, mask, act, ret = batch
    logits, v = net(obs)
    logits = logits.masked_fill(~mask, -1e9)
    dist = Categorical(logits=logits)
    logp = dist.log_prob(act)
    ent = dist.entropy()

    adv = ret - v.detach()
    if adv.numel() > 1:
        # 单步回合时 std 的自由度为 0，会算出 NaN，所以必须先判样本数
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    pi_loss = -(logp * adv).mean()
    v_loss = F.mse_loss(v, ret)
    loss = pi_loss + vf_coef * v_loss - ent_coef * ent.mean()

    if not torch.isfinite(loss):
        opt.zero_grad(set_to_none=True)
        return {"loss": float("nan"), "entropy": float(ent.mean().item())}

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
    opt.step()

    return {"loss": float(loss.item()), "entropy": float(ent.mean().item())}


# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate_vs(net: ActorCritic, opp, n_games: int, rng: random.Random) -> float:
    score = 0.0
    for i in range(n_games):
        seat = i % 2
        game = BuckshotGame(rng=rng)
        while not game.done:
            p = game.turn
            if p == seat:
                a, _, _ = net.act(game.observe(p), game.action_mask(p), greedy=True)
            elif isinstance(opp, ActorCritic):
                a, _, _ = opp.act(game.observe(p), game.action_mask(p), greedy=True)
            else:
                a = opp(game, p, rng)
            game.step(a)
        if game.winner == seat:
            score += 1.0
        elif game.winner == -1:
            score += 0.5
    return score / n_games


# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=4, help="迭代几代")
    ap.add_argument("--episodes", type=int, default=3000, help="每代训练局数")
    ap.add_argument("--init", type=str, default="runs/selfplay-20k/agent.pt")
    ap.add_argument("--out", type=str, default="runs/evolve")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.012)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--heur-ratio", type=float, default=0.25,
                    help="对手池里启发式的采样占比，防止退化")
    ap.add_argument("--eval-games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    base = ActorCritic.load(args.init)
    gen0 = ActorCritic.load(args.init)
    pool: List[ActorCritic] = [gen0]          # 历史各代，全部冻结

    print(f"device={device}  起始={args.init}")
    print(f"{'代':>3} {'vs启发式':>9} {'vs第0代':>9} {'loss':>7} {'熵':>6} {'耗时':>7}")

    curve_path = os.path.join(args.out, "evolution.csv")
    with open(curve_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gen", "winrate_heuristic", "winrate_gen0", "loss", "entropy", "seconds"])

        wr_h0 = evaluate_vs(base, OPPONENTS["heuristic"], args.eval_games, rng)
        w.writerow([0, f"{wr_h0:.4f}", f"{0.5:.4f}", "", "", ""])
        print(f"{0:>3} {wr_h0:>9.3f} {0.5:>9.3f} {'-':>7} {'-':>6} {'-':>7}", flush=True)

        for gen in range(1, args.gens + 1):
            net = ActorCritic.load(args.init if gen == 1 else os.path.join(args.out, f"gen_{gen-1}.pt")).to(device)
            net.train()
            opt = torch.optim.Adam(net.parameters(), lr=args.lr)

            t0 = time.time()
            stats = {"loss": 0.0, "entropy": 0.0}
            for ep in range(1, args.episodes + 1):
                game, traj, seat = play_vs(net, pool, rng, args.heur_ratio)
                batch = build_batch(traj, game, seat, args.gamma, device)
                if batch is not None:
                    stats = update(net, opt, batch, args.gamma, args.ent_coef, args.vf_coef)

            path = os.path.join(args.out, f"gen_{gen}.pt")
            net.save(path, {"obs_dim": OBS_DIM, "n_actions": N_ACTIONS, "hidden": 96,
                            "gru": 32, "depth": 2, "dropout": 0.1,
                            "gen": gen, "episodes": args.episodes})

            net.eval()
            wr_h = evaluate_vs(net, OPPONENTS["heuristic"], args.eval_games, rng)
            wr_g0 = evaluate_vs(net, gen0, args.eval_games, rng)
            el = time.time() - t0

            w.writerow([gen, f"{wr_h:.4f}", f"{wr_g0:.4f}",
                        f"{stats['loss']:.4f}", f"{stats['entropy']:.4f}", f"{el:.1f}"])
            f.flush()
            print(f"{gen:>3} {wr_h:>9.3f} {wr_g0:>9.3f} "
                  f"{stats['loss']:>7.4f} {stats['entropy']:>6.3f} {el:>6.1f}s", flush=True)

            pool.append(ActorCritic.load(path))   # 新一代进池，供后续代对抗

    print(f"\n曲线 → {curve_path}")
    print(f"最终 → {os.path.join(args.out, f'gen_{args.gens}.pt')}")


if __name__ == "__main__":
    main()
