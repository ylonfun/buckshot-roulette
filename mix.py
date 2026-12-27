"""混策智能体：每次决策按概率在两条策略间切换。

为什么：轮转赛显示单点策略之间存在循环克制（谁都能被针对）。
混策把"对方知道我用哪一套"变成"对方得同时防两套"，是不要重训就能
抬高最差对局的手段。代价是可能牺牲一点平均分——必须实测。
"""

from __future__ import annotations


class MixAgent:
    def __init__(self, a, b, p: float = 0.5):
        self.a = a
        self.b = b
        self.p = p

    def act(self, g, p_seat, rng):
        who = self.a if rng.random() < self.p else self.b
        return who.act(g, p_seat, rng)
