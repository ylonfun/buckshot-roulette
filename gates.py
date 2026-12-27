"""
定向闸门实验
============
画像（_diag_profile.py）暴露出两个具体的、可量化的偏差：

  G1  已知实弹 + 手里有锯 + 对手血 >1：只有 12~15% 的情况装锯。
      1 伤变 2 伤是纯收益（唯一代价是多花一个道具），应该接近 100%。

  G2  未知弹仓且实弹概率低（<0.35）：几乎从不打自己（1~2%），
      但这时打对手有 65% 概率是白发一枪、交掉回合。这是"空弹打自己"
      那个盲点在**未知局面**下的残留——锚定数据只覆盖了"已知弹种"。

这两个闸门分开测，不打包，避免又一次把好东西和坏东西混在一起。
"""

from __future__ import annotations

from game import Act

I_SAW, I_GLASS, I_CIG, I_BEER, I_CUFF, I_PHONE, I_INV, I_PILL, I_ADR = range(9)


def gated_act(net, g, p: int, gates: str):
    legal = set(g.legal_actions(p))
    opp = 1 - p
    known = g.known[p]
    hp, ohp = g.hp[p], g.hp[opp]
    rem = g.remaining
    pl = (g.live_left() / rem) if rem else 0.0

    if "1" in gates and known is True and Act.SAW in legal and ohp > 1:
        return Act.SAW

    if ("2" in gates and known is None and pl < 0.35 and Act.SELF in legal
            and g.hp[p] >= 2 and not g.saw):
        return Act.SELF

    return net.act(g.observe(p), g.action_mask(p), greedy=True)[0]
