"""
消融实验：哪些结构真的有用
============================
每个配置独立训练同样的局数（固定种子），在**同一批**对手上评估。

判断标准：
  - vs 启发式 800 局，标准误约 1.5pp
  - 与基线的差距超过 2 倍标准误（约 3pp）才算真差异
  - 差距在 3pp 以内一律当作"没区别"

用法：
    python ablate.py --episodes 3000
"""
from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List

import torch

from agent import ActorCritic, param_count
from game import BuckshotGame, OBS_DIM, N_ACTIONS
from opponents import OPPONENTS
from train import play_self, update


CONFIGS: List[Dict] = [
    ("基线 GRU+残差×2+drop0.1", dict(hidden=96, gru=32, depth=2, dropout=0.1, use_gru=True), 0.0),
    ("无 GRU（同容量 MLP 读序列）", dict(hidden=96, gru=32, depth=2, dropout=0.1, use_gru=False), 0.0),
    ("无残差（depth=0）", dict(hidden=96, gru=32, depth=0, dropout=0.1, use_gru=True), 0.0),
    ("无 dropout", dict(hidden=96, gru=32, depth=2, dropout=0.0, use_gru=True), 0.0),
    ("dropout 0.2", dict(hidden=96, gru=32, depth=2, dropout=0.2, use_gru=True), 0.0),
    ("dropout 0.3", dict(hidden=96, gru=32, depth=2, dropout=0.3, use_gru=True), 0.0),
    ("纯 L2（无 drop，wd=1e-4）", dict(hidden=96, gru=32, depth=2, dropout=0.0, use_gru=True), 1e-4),
    ("drop0.1 + wd=1e-4", dict(hidden=96, gru=32, depth=2, dropout=0.1, use_gru=True), 1e-4),
    ("残差×3", dict(hidden=96, gru=32, depth=3, dropout=0.1, use_gru=True), 0.0),
    ("瘦身 hidden=64", dict(hidden=64, gru=16, depth=2, dropout=0.1, use_gru=True), 0.0),
    ("全拆（MLP+无残差+无drop）", dict(hidden=96, gru=32, depth=0, dropout=0.0, use_gru=False), 0.0),
]


@torch.no_grad()
def evaluate(net: ActorCritic, opp_name: str, n_games: int, seed: int) -> float:
    """固定评估集：每个配置都用同一个 seed，对手的随机序列完全一致。"""
    opp = OPPONENTS[opp_name]
    rng = random.Random(seed)
    net.eval()
    score = 0.0
    for i in range(n_games):
        seat = i % 2
        game = BuckshotGame(rng=rng)
        while not game.done:
            p = game.turn
            if p == seat:
                a, _, _ = net.act(game.observe(p), game.action_mask(p), greedy=True)
            else:
                a = opp(game, p, rng)
            game.step(a)
        if game.winner == seat:
            score += 1.0
        elif game.winner == -1:
            score += 0.5
    return score / n_games


def train_one(cfg: Dict, episodes: int, seed: int, lr: float = 3e-4,
              gamma: float = 0.99, ent_coef: float = 0.01, vf_coef: float = 0.5,
              augment: bool = False, weight_decay: float = 0.0) -> ActorCritic:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    net = ActorCritic(**cfg)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)

    for ep in range(1, episodes + 1):
        game, traj = play_self(net, rng)
        if augment:
            _augment(traj)
        update(net, opt, traj, game, gamma, ent_coef, vf_coef, "cpu")
    return net


def _augment(traj: Dict) -> None:
    """视角镜像增强：把每个样本看成'对手视角'，动作 SELF↔OTHER 同步交换。

    血量、道具、被铐、手铐用量这些对称位互换，弹仓与手锯保持不变。
    镜像样本单独放在 traj[p]["mirror"] 里，由 build_batch 用"胜负取反"的回报
    单独计算折扣，不能和原样本混在同一个列表（否则折扣长度和回报符号都会错）。
    """
    for p in (0, 1):
        new_obs, new_act, new_mask = [], [], []
        for obs, a, m in zip(traj[p]["obs"], traj[p]["act"], traj[p]["mask"]):
            o = list(obs)
            o[0], o[1] = o[1], o[0]
            o[9:18], o[18:27] = o[18:27], o[9:18]
            o[28], o[29] = o[29], o[28]
            o[31], o[32] = o[32], o[31]
            na = {5: 6, 6: 5}.get(a, a)
            nm = list(m)
            nm[5], nm[6] = m[6], m[5]
            new_obs.append(o)
            new_act.append(na)
            new_mask.append(nm)
        traj[p]["mirror"] = {"obs": new_obs, "act": new_act, "mask": new_mask,
                             "rew": [-x for x in (traj[p].get("rew") or
                                                  [0.0] * len(new_act))]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3000)
    ap.add_argument("--eval-games", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/ablation.json")
    args = ap.parse_args()

    rows = []
    print(f"{'配置':<28} {'参数':>7} {'vs随机':>8} {'vs启发式':>9} {'耗时':>7}")
    for name, cfg, wd in CONFIGS:
        t0 = time.time()
        net = train_one(cfg, args.episodes, args.seed, weight_decay=wd)
        el = time.time() - t0
        wr_r = evaluate(net, "random", 400, seed=777)
        wr_h = evaluate(net, "heuristic", args.eval_games, seed=999)
        rows.append({"配置": name, "参数": param_count(net),
                     "vs随机": round(wr_r, 3), "vs启发式": round(wr_h, 3),
                     "秒": round(el, 1), "cfg": cfg, "wd": wd})
        print(f"{name:<28} {param_count(net):>7,} {wr_r:>8.3f} {wr_h:>9.3f} {el:>6.0f}s", flush=True)
        torch.save({"state_dict": net.state_dict(), "meta": {**cfg, "obs_dim": OBS_DIM,
                                                             "n_actions": N_ACTIONS,
                                                             "name": name}},
                   f"runs/ablate_{len(rows)}.pt")

    # 数据增强单独一组，跟基线对比
    base_cfg = CONFIGS[0][1]
    t0 = time.time()
    net = train_one(base_cfg, args.episodes, args.seed, augment=True)
    el = time.time() - t0
    wr_r = evaluate(net, "random", 400, seed=777)
    wr_h = evaluate(net, "heuristic", args.eval_games, seed=999)
    rows.append({"配置": "基线 + 视角镜像增强", "参数": param_count(net),
                 "vs随机": round(wr_r, 3), "vs启发式": round(wr_h, 3),
                 "秒": round(el, 1), "cfg": base_cfg, "wd": 0.0})
    print(f"{'基线 + 视角镜像增强':<28} {param_count(net):>7,} {wr_r:>8.3f} {wr_h:>9.3f} {el:>6.0f}s")
    torch.save({"state_dict": net.state_dict(), "meta": {**CONFIGS[0][1], "obs_dim": OBS_DIM,
                                                         "n_actions": N_ACTIONS,
                                                         "name": "augment"}},
               "runs/ablate_aug.pt")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"\n结果 → {args.out}")


if __name__ == "__main__":
    main()
