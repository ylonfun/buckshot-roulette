"""两个策略网络取平均 logits 的集成体。

为什么值得试：同一个训练过程的不同快照，错误往往不相关；把 logits 相加再取 argmax
相当于让两个"判断"投票。网页里两份权重本来就都在（NET_OLD / NET_NEW），
如果集成确实更强，改动只有 modelAct 里几行。
"""

from __future__ import annotations

import torch

from agent import ActorCritic


class EnsembleAgent:
    def __init__(self, paths):
        self.nets = [ActorCritic.load(p) for p in paths]

    @torch.no_grad()
    def act(self, g, p, rng):
        obs = g.observe(p)
        mask = g.action_mask(p)
        x = torch.tensor([obs], dtype=torch.float32)
        m = torch.tensor([mask], dtype=torch.bool)
        total = None
        for net in self.nets:
            lg, _ = net(x)
            lg = lg.masked_fill(~m, -1e9)
            total = lg if total is None else total + lg
        return int(total.argmax(-1).item())
