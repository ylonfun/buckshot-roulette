"""
基准对手
========
random    : 合法动作里均匀乱选
heuristic : 手写规则。9 种道具都会用，是训练网络的"陪练天花板"。

启发式的决策顺序刻意写成这样：
    已知实弹 → 装锯打人
    已知空弹 → 残血对手就逆变器翻成实弹打，否则打自己保回合
    未知弹   → 先回血（烟 / 药）→ 手铐 → 放大镜 → 手机 → 肾上腺素 → 按概率打
"""

from __future__ import annotations

import random

from game import Act, MAX_HP


def random_opp(game, p: int, rng: random.Random) -> int:
    return rng.choice(game.legal_actions(p))


def heuristic_opp(game, p: int, rng: random.Random) -> int:
    legal = set(game.legal_actions(p))
    opp = 1 - p
    known = game.known[p]

    rem = game.remaining
    p_live = (game.live_left() / rem) if rem > 0 else 0.0
    hp, ohp = game.hp[p], game.hp[opp]

    # 1) 已知下一发
    if known is True:
        if Act.SAW in legal and ohp > 1:
            return Act.SAW
        return Act.OTHER
    if known is False:
        if Act.INV in legal and ohp <= 2:
            return Act.INV
        return Act.SELF

    # 2) 残血先自保
    if hp <= 2 and Act.CIG in legal:
        return Act.CIG
    if 2 <= hp <= 3 and Act.PILL in legal:
        return Act.PILL

    # 3) 手铐 + 高实弹概率 = 连打窗口
    if (Act.CUFF in legal and p_live >= 0.7
            and ohp <= 3 and hp > 2):
        return Act.CUFF

    # 4) 信息优先
    if Act.GLASS in legal:
        return Act.GLASS
    if Act.PHONE in legal and rem >= 3 and 0.35 < p_live < 0.65:
        return Act.PHONE

    # 5) 血厚时抢道具
    if Act.ADR in legal and hp >= 5:
        return Act.ADR

    # 6) 按实弹条件概率决策
    if p_live >= 0.5:
        if Act.SAW in legal and ohp > 1 and p_live > 0.6:
            return Act.SAW
        return Act.OTHER
    return Act.SELF


OPPONENTS = {
    "random": random_opp,
    "heuristic": heuristic_opp,
}
