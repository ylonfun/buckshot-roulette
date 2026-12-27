"""
批量版一步精确期望搜索
======================
原 solver.py 每个 (动作, 弹仓排列) 都单独调一次 net.value_of，一次决策 385 次
单样本前向，光评估就要上百毫秒。这里把所有叶子状态攒成一个 batch 一次前向，
同样的搜索质量，速度快一到两个数量级。

搜索语义与原版一致：
    枚举我视角下等可能的弹仓排列 → 每个动作在每个排列下走一步
    → 用网络估后继状态的价值（对方回合取负）→ 取期望最大的动作
"""

from __future__ import annotations

import random

import torch

from agent import ActorCritic
from game import BuckshotGame
from solver import possible_shells


@torch.no_grad()
def best_action(game: BuckshotGame, p: int, net: ActorCritic) -> int:
    legal = game.legal_actions(p)
    if len(legal) == 1:
        return legal[0]

    shells_list = list(possible_shells(game, p)) or [list(game.shells)]
    w = 1.0 / len(shells_list)
    device = next(net.parameters()).device

    # 第一遍：把所有叶子状态收集起来
    acts, states = [], []          # states: (obs, sign)  sign=+1 我方回合 / -1 对方回合
    for a in legal:
        for shells in shells_list:
            snap = game.snapshot()
            game.shells = list(shells)
            try:
                game.step(a)
                if game.done:
                    if game.winner == -1:
                        val = (0.0, 0.0)
                    else:
                        val = (1.0 if game.winner == p else -1.0, 0.0)
                    states.append(None)
                    acts.append((a, val[0]))
                else:
                    q = game.turn
                    states.append((game.observe(q), 1.0 if q == p else -1.0))
                    acts.append((a, None))
            except (ValueError, RuntimeError):
                states.append(None)
                acts.append((a, -1.0))
            finally:
                game.restore(snap)

    idx = [i for i, s in enumerate(states) if s is not None]
    if idx:
        x = torch.tensor([states[i][0] for i in idx], dtype=torch.float32, device=device)
        _, v = net(x)
        v = v.cpu().tolist()
        for k, i in enumerate(idx):
            acts[i] = (acts[i][0], float(v[k]) * states[i][1])

    tot = {a: 0.0 for a in legal}
    for a, val in acts:
        tot[a] += val

    return max(legal, key=lambda a: tot[a] * w)


class SolverAgent:
    def __init__(self, path: str):
        self.net = ActorCritic.load(path)

    def act(self, g, p, rng):
        return best_action(g, p, self.net)


if __name__ == "__main__":
    import argparse
    from _bench import run

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/anchor03/agent.pt")
    ap.add_argument("--opp", default="expert")
    ap.add_argument("--games", type=int, default=400)
    args = ap.parse_args()
    run(f"{args.model}:solver2", args.opp, args.games, 20261205, False)
