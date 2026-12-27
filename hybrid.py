"""
网络 + 规则闸门（Hybrid）
=========================
思路：网络负责"该怎么打"的整体判断，但有几条**严格占优**的规则不该交给它
去试错——这些是任何会打的人都不会做错的事。把它们写成硬闸门叠在策略前面。

闸门清单（每一条都能证明是占优或近似占优的）：
  1. 已知下一发是空弹：打自己（不掉血、保留回合）。装了锯且能喝酒时先喝酒，
     否则锯会被这一枪白白清掉。
  2. 已知下一发是实弹：血够就先装锯（1 伤变 2 伤），再打对手。
  3. 血 1：先抽/吃药保命，别急着开枪。
  4. 逆变器的正确时机：下一发实弹概率 < 0.5 时翻成实弹再打——翻完还是自己的回合，
     等于把一枚空弹变成一枚实弹，几乎无成本。血 1 时不翻（怕对手有铐）。
  5. 过期药血 1 不吃（50% 直接死），网络偶尔会犯。
  6. 啤酒只有"装了锯 + 已知空弹"才喝，其他情况打自己更省。

用法：
    python _bench.py --agent "runs/xxx.pt:hybrid" --opp expert --games 800
"""

from __future__ import annotations

from game import Act, MAX_HP

I_SAW, I_GLASS, I_CIG, I_BEER, I_CUFF, I_PHONE, I_INV, I_PILL, I_ADR = range(9)


def p_next_live(g, p) -> float:
    from expert import p_next_live as f
    return f(g, p)


def hybrid_act(net, g, p: int, use_gate: bool = True):
    legal = set(g.legal_actions(p))
    opp = 1 - p
    it = g.items[p]
    hp, ohp = g.hp[p], g.hp[opp]
    rem = g.remaining
    known = g.known[p]

    def has(a):
        return a in legal

    if use_gate:
        # 3. 保命：血 1 先补
        if hp == 1 and has(Act.CIG):
            return Act.CIG

        # 1&2. 已知弹种
        if known is False:
            if g.saw and has(Act.BEER) and rem > 1:
                return Act.BEER
            if has(Act.INV):
                return Act.INV
            if has(Act.SELF):
                return Act.SELF
        if known is True:
            if has(Act.SAW) and ohp > 1:
                return Act.SAW
            if has(Act.OTHER):
                return Act.OTHER

        # 4. 逆变器：低实弹概率时把空弹翻成实弹
        if has(Act.INV) and known is None and hp >= 2 and rem >= 1:
            pl = p_next_live(g, p)
            if pl < 0.45:
                return Act.INV

        # 5. 血 1 不吃药；6. 啤酒只用来保锯
        if has(Act.PILL) and hp <= 1:
            legal.discard(Act.PILL)
        if has(Act.BEER) and not (g.saw and known is False and rem > 1):
            legal.discard(Act.BEER)

    mask = [(i in legal) for i in range(11)]
    return net.act(g.observe(p), mask, greedy=True)[0]
