"""参数化的"人味儿"对手：用来当被侦察对象，验证"几局能认准一个人的风格"。

六个连续风格量（0~1），每一个都直接改变出牌方式：
    aggr   实弹概率不明时，多倾向打人还是先打自己（0=偏自保，1=偏进攻）
    cuff   多爱用手铐
    item   多爱早点把道具打出去（0=攒着，1=马上用）
    risk   面对"未知弹"敢不敢赌（影响是否在 P 中间值时出手）
    prob   对实弹概率的敏感度（0=完全不管概率，1=严格按概率决策）
    inv    多爱用逆变器
"""
from __future__ import annotations

import random
from dataclasses import dataclass, asdict

from game import (Act, BuckshotGame, I_SAW, I_GLASS, I_CIG, I_BEER,
                  I_CUFF, I_PHONE, I_INV, I_PILL, I_ADR, MAX_HP)


@dataclass
class Style:
    aggr: float = 0.5
    cuff: float = 0.3
    item: float = 0.5
    risk: float = 0.5
    prob: float = 0.5
    inv: float = 0.3

    def vec(self):
        return [self.aggr, self.cuff, self.item, self.risk, self.prob, self.inv]


PRESETS = {
    "莽夫": Style(aggr=0.95, cuff=0.1, item=0.3, risk=0.9, prob=0.1, inv=0.2),
    "老阴": Style(aggr=0.25, cuff=0.8, item=0.85, risk=0.2, prob=0.9, inv=0.7),
    "算牌": Style(aggr=0.55, cuff=0.5, item=0.6, risk=0.3, prob=1.0, inv=0.5),
    "囤货": Style(aggr=0.4, cuff=0.5, item=0.05, risk=0.4, prob=0.5, inv=0.1),
    "手铐流": Style(aggr=0.5, cuff=1.0, item=0.7, risk=0.5, prob=0.6, inv=0.4),
    "赌狗": Style(aggr=0.8, cuff=0.2, item=0.5, risk=1.0, prob=0.05, inv=0.9),
}


class StyleBot:
    """按风格量做决策；不学习，纯规则加权，用来当"某个具体的人"。"""

    def __init__(self, style: Style, seed: int = 0):
        self.s = style
        self.rng = random.Random(seed)

    def act(self, g: BuckshotGame, p: int) -> int:
        s, rng = self.s, self.rng
        legal = g.legal_actions(p)
        if len(legal) == 1:
            return legal[0]
        opp = 1 - p
        it = g.items[p]
        r = max(0, len(g.shells) - g.idx)
        pl = g.p_next_live(p)                      # 我看得到的实弹概率
        known = g.known[p] is not None or any(e[0] == g.idx for e in g.phone[p].items())

        def want(a, w):
            return a in legal and rng.random() < w

        # 已知这一发：按确定信息走（越爱算牌越稳）
        if known:
            if g.cuffed[opp] and g.hp[opp] <= 1:
                return Act.OTHER
            if pl >= 1.0:
                if want(Act.CUFF, s.cuff * 0.8):
                    return Act.CUFF
                if want(Act.SAW, 0.5 * s.prob):
                    return Act.SAW
                return Act.OTHER
            # 确定是空弹：打自己保出手权，是最优
            return Act.SELF

        # 道具（按 item 权重决定用不用，越"囤货"越不用）
        w = s.item
        if it[I_SAW] > 0 and s.prob > 0.4 and want(Act.SAW, 0.5 * w):
            return Act.SAW
        if it[I_GLASS] > 0 and want(Act.GLASS, 0.6 * w):
            return Act.GLASS
        if it[I_CIG] > 0 and g.hp[p] <= MAX_HP - 1 and want(Act.CIG, 0.7 * w):
            return Act.CIG
        if it[I_BEER] > 0 and want(Act.BEER, 0.35 * w):
            return Act.BEER
        if it[I_CUFF] > 0 and not g.cuffed[opp] and want(Act.CUFF, s.cuff * w):
            return Act.CUFF
        if it[I_PHONE] > 0 and want(Act.PHONE, 0.4 * w):
            return Act.PHONE
        if it[I_INV] > 0 and want(Act.INV, s.inv * w * (0.5 + pl)):
            return Act.INV
        if it[I_PILL] > 0 and g.hp[p] <= 3 and want(Act.PILL, 0.5 * w):
            return Act.PILL
        if it[I_ADR] > 0 and want(Act.ADR, 0.4 * w):
            return Act.ADR

        # 未知：按对概率的敏感度 + 赌性决定打谁
        shoot_other = pl * s.prob + s.aggr * (1 - s.prob)
        shoot_other = 0.5 + (shoot_other - 0.5) * (0.4 + 0.6 * s.risk)
        return Act.OTHER if rng.random() < shoot_other else Act.SELF


def random_style(rng: random.Random) -> Style:
    return Style(aggr=rng.random(), cuff=rng.random(), item=rng.random(),
                 risk=rng.random(), prob=rng.random(), inv=rng.random())
