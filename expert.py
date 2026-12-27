"""
规则派「强玩家」对手
====================
目的：给 AI 一个比现有 heuristic 更接近"会算的人"的对手，用来衡量真实强度。

和 opponents.heuristic_opp 的区别：
  1. 用**枚举弹仓排列**算边际概率，而不是 live_left/remaining 的粗估。
     有手机/放大镜揭示的位置时，两者会分叉，专家用的是准的。
  2. 道具按局面价值排序，而不是固定顺序：锯只在能造成有效伤害时装，
     啤酒只在"装了锯 + 已知空弹"这种会浪费锯的局面才用（其他时候打自己更省）。
  3. 会做连招：手铐 → 锯 → 实弹 = 一轮 3 点；逆变器翻空弹成实弹再补枪。
  4. 绝不使用 p 看不到的信息（只读 g.known[p] / g.phone[p]）。
"""

from __future__ import annotations

import random
from itertools import combinations

from game import Act, MAX_HP

I_SAW, I_GLASS, I_CIG, I_BEER, I_CUFF, I_PHONE, I_INV, I_PILL, I_ADR = range(9)


def _arrangements(g, p):
    """p 视角下弹仓剩余部分所有等可能的排列。"""
    idx, n = g.idx, len(g.shells)
    known = {}
    for i in range(idx, n):
        if i in g.phone[p]:
            known[i] = g.phone[p][i]
    if g.known[p] is not None and idx < n:
        known[idx] = g.known[p]

    unknown = [i for i in range(idx, n) if i not in known]
    live_known = sum(1 for v in known.values() if v)
    live_unknown = g.live_left() - live_known
    if live_unknown < 0 or live_unknown > len(unknown):
        return [list(g.shells)]
    out = []
    for combo in combinations(unknown, live_unknown):
        s = set(combo)
        shells = list(g.shells)
        for i in unknown:
            shells[i] = i in s
        out.append(shells)
    return out


def p_next_live(g, p):
    arr = _arrangements(g, p)
    if not arr:
        return 0.0
    return sum(1 for a in arr if a[g.idx]) / len(arr)


def _prob_more_live_than_blank(g, p):
    """下一发之后还有没有实弹：用来判断"打空了会不会立刻重装"。"""
    arr = _arrangements(g, p)
    if not arr:
        return 0.0
    n = len(arr)
    ok = sum(1 for a in arr if any(a[g.idx + 1:]))
    return ok / n


def expert_opp(g, p: int, rng: random.Random) -> int:
    legal = set(g.legal_actions(p))
    opp = 1 - p
    it = g.items[p]
    hp, ohp = g.hp[p], g.hp[opp]
    rem = g.remaining
    known = g.known[p]
    pl = p_next_live(g, p)

    def has(a):
        return a in legal

    # ---------- 0. 保命 ----------
    if hp == 1 and has(Act.CIG):
        return Act.CIG
    # 药：血 2~3 吃，EV +0.5；血 1 吃是赌命，不做
    if 2 <= hp <= 3 and has(Act.PILL) and not has(Act.CIG):
        return Act.PILL
    # 烟：血不满就抽，纯赚（背包 4 格，留着不会更值钱）
    if hp < MAX_HP and has(Act.CIG) and hp <= 5:
        return Act.CIG

    # ---------- 1. 已知下一发 ----------
    if known is True:
        if has(Act.SAW) and ohp > 1:
            return Act.SAW
        if has(Act.CUFF) and ohp >= 3 and not g.cuffed[opp]:
            return Act.CUFF
        if has(Act.OTHER):
            return Act.OTHER

    if known is False:
        # 装了锯、下一发是空弹：别浪费锯，用啤酒退掉（保留锯与出手权）
        if g.saw and has(Act.BEER) and rem > 1:
            return Act.BEER
        # 逆变器把空弹翻成实弹，直接补一枪（装了锯就是 2 点）
        if has(Act.INV):
            return Act.INV
        if has(Act.SELF):
            return Act.SELF

    # ---------- 2. 信息：放大镜最优先（不消耗回合） ----------
    if known is None and has(Act.GLASS) and rem >= 2:
        return Act.GLASS

    # ---------- 3. 逆变器的时机：概率偏低但对手快没血 ----------
    if known is None and has(Act.INV) and pl < 0.35 and ohp <= 2:
        return Act.INV

    # ---------- 4. 手铐：高实弹概率下换一个连打窗口 ----------
    if (has(Act.CUFF) and not g.cuffed[opp] and not g.cuff_used[p]
            and pl >= 0.62 and ohp >= 3 and hp >= 3):
        return Act.CUFF

    # ---------- 5. 手机：信息还缺、弹仓还长 ----------
    if known is None and has(Act.PHONE) and rem >= 3:
        return Act.PHONE

    # ---------- 6. 肾上腺素：血够厚才花这个回合 ----------
    if has(Act.ADR) and hp >= 4 and sum(g.items[opp]) > 0:
        return Act.ADR

    # ---------- 7. 开枪：按精确边际概率下注 ----------
    if pl >= 0.5:
        if has(Act.SAW) and ohp > 1 and pl >= 0.6 and hp >= 2:
            return Act.SAW
        if has(Act.OTHER):
            return Act.OTHER
    else:
        # 空弹概率大：打自己最赚（不掉血、保留回合）
        if has(Act.SELF):
            return Act.SELF
        if has(Act.OTHER):
            return Act.OTHER

    return sorted(legal)[0]


OPPONENTS = {"expert": expert_opp}
