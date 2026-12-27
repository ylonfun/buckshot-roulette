"""
两层前瞻搜索（expectimax over 弹仓 × 对手策略模型）
==================================================
一层搜索（solver.py）之前测出来 ≈ 纯网络，原因很清楚：叶子直接用网络估值，
V 不准，前瞻只是把误差放大 35 倍再平均。

两层不一样：第一层枚举我的动作与弹仓排列，**第二层把对手的回应也展开**，
对手的选点用网络策略（argmax）近似。也就是说搜索现在能看到"我这枪打出去，
对手下一手会怎么还给我"，而不只是"打完这个局面值多少"。

实现要点：所有中间状态攒成 batch 前向两次，避免几千次单样本推理。

用法：
    python _bench.py --agent "runs/xxx.pt:two" --opp expert --games 400
"""

from __future__ import annotations

import torch

from agent import ActorCritic
from game import BuckshotGame
from solver import possible_shells


def _legal_mask(g, p):
    return g.action_mask(p)


@torch.no_grad()
def best_action_two(game: BuckshotGame, p: int, net: ActorCritic,
                    top_k: int = 6) -> int:
    legal = game.legal_actions(p)
    if len(legal) == 1:
        return legal[0]

    shells_list = list(possible_shells(game, p)) or [list(game.shells)]
    device = next(net.parameters()).device
    orig = game.snapshot()

    # 用策略先验剪枝：只搜最有希望的 top_k 个动作（保底包含 SELF / OTHER）
    x0 = torch.tensor([game.observe(p)], dtype=torch.float32, device=device)
    m0 = torch.tensor([game.action_mask(p)], dtype=torch.bool, device=device)
    lg0, _ = net(x0)
    lg0 = lg0.masked_fill(~m0, -1e9).squeeze(0).cpu().tolist()
    ranked = sorted(legal, key=lambda a: -lg0[a])
    cand = set(ranked[:top_k]) | {a for a in (5, 6) if a in legal}
    cand = [a for a in legal if a in cand]

    # ---- 第 1 层：展开我的动作 × 弹仓排列 ----
    nodes = []      # (action, state_after_my_move) ; state 由 snap 表示
    for a in cand:
        for shells in shells_list:
            snap = game.snapshot()
            game.shells = list(shells)
            try:
                game.step(a)
                nodes.append((a, game.snapshot(), game.done, game.winner))
            except (ValueError, RuntimeError):
                nodes.append((a, snap, True, 1 - p))
            game.restore(snap)

    # ---- 第 2 层：对手回应（网络 argmax） ----
    opp_obs, opp_mask, opp_idx = [], [], []
    for i, (a, snap, done, winner) in enumerate(nodes):
        if done:
            continue
        game.restore(snap)
        if game.turn != p:
            opp_obs.append(game.observe(1 - p))
            opp_mask.append(game.action_mask(1 - p))
            opp_idx.append(i)

    opp_act = {}
    if opp_idx:
        x = torch.tensor(opp_obs, dtype=torch.float32, device=device)
        m = torch.tensor(opp_mask, dtype=torch.bool, device=device)
        lo, _ = net(x)
        lo = lo.masked_fill(~m, -1e9)
        acts = lo.argmax(-1).cpu().tolist()
        for k, i in enumerate(opp_idx):
            opp_act[i] = int(acts[k])

    # ---- 叶子估值：批量 ----
    leaf_obs, leaf_sign, leaf_idx, leaf_const = [], [], [], {}
    for i, (a, snap, done, winner) in enumerate(nodes):
        if done:
            leaf_const[i] = 0.0 if winner == -1 or winner is None else (
                1.0 if winner == p else -1.0)
            continue
        game.restore(snap)
        if game.turn != p:
            game.step(opp_act[i])
            if game.done:
                leaf_const[i] = 0.0 if game.winner in (-1, None) else (
                    1.0 if game.winner == p else -1.0)
                continue
        q = game.turn
        leaf_obs.append(game.observe(q))
        leaf_sign.append(1.0 if q == p else -1.0)
        leaf_idx.append(i)

    vals = {}
    if leaf_idx:
        x = torch.tensor(leaf_obs, dtype=torch.float32, device=device)
        _, v = net(x)
        v = v.cpu().tolist()
        for k, i in enumerate(leaf_idx):
            vals[i] = float(v[k]) * leaf_sign[k]

    tot = {a: 0.0 for a in cand}
    for i, (a, snap, done, winner) in enumerate(nodes):
        tot[a] += vals.get(i, leaf_const.get(i, 0.0))

    game.restore(orig)
    return max(cand, key=lambda a: tot[a])


class TwoPlyAgent:
    def __init__(self, path: str):
        self.net = ActorCritic.load(path)

    def act(self, g, p, rng):
        return best_action_two(g, p, self.net)
