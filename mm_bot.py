"""
把"无道具子局的精确最优"搬进完整游戏
=====================================
`cfr_freegame.py` 证明了：没有道具时，每发子弹该打谁有精确答案，而且 Gen5 在子局里会白送 17-19 个百分点。
问题是——**完整游戏里道具满地都是**，这个 19pp 到底能不能兑现？

三个探针（都基于 Gen5，只改"射击决策"这一件事）：
  pure  —— 完全忽略道具，只按子局表打（本格派基准，衡量"纯最优射法"本身多强）
  atk   —— Gen5 想开枪时，一律改成打对手（把"打对手占优"这条结论硬塞进去）
  best  —— Gen5 想开枪时，换成子局表的精确最优动作（道具玩法保留原样）

    python _bench.py --agent mm_pure --opp expert --games 2000
    python _bench.py --agent mm_atk  --opp runs/big4/agent.pt --games 2000
    python _bench.py --agent mm_best --opp runs/big4/agent.pt --games 2000

表缓存在 `runs/freegame_V.pkl`，第一次跑会现场解（几十秒）。
"""

from __future__ import annotations

import os
import pickle

SELF, OTHER = 5, 6
CACHE_PATH = os.path.join("runs", "freegame_V.pkl")

_V = None


def table():
    global _V
    if _V is not None:
        return _V
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "rb") as f:
            _V = pickle.load(f)
        return _V
    from cfr_freegame import build
    _V = build()
    os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(_V, f)
    return _V


def best_action(V, h0, h1, L, B, turn):
    """该谁开枪时，谁的最优选择。V 恒为玩家 0 的胜率。"""
    if L <= 0:
        # 全空弹：打谁都一样（都是保留/交出回合），按打对手算
        return OTHER
    if L + B <= 0:
        return OTHER
    pl = L / (L + B)
    if turn == 0:
        s = pl * V[max(h0 - 1, 0)][h1][L - 1][B][1] + (1 - pl) * V[h0][h1][L][B - 1][0]
        o = pl * V[h0][max(h1 - 1, 0)][L - 1][B][1] + (1 - pl) * V[h0][h1][L][B - 1][1]
        return SELF if s >= o else OTHER
    s = pl * V[h0][max(h1 - 1, 0)][L - 1][B][0] + (1 - pl) * V[h0][h1][L][B - 1][1]
    o = pl * V[max(h0 - 1, 0)][h1][L - 1][B][0] + (1 - pl) * V[h0][h1][L][B - 1][0]
    return SELF if s <= o else OTHER


def counts(g):
    return g.hp[0], g.hp[1], g.live_left(), g.blank_left()


class MMAgent:
    def __init__(self, base, mode):
        self.mode = mode
        self.V = table()
        self.net = None
        if mode != "pure":
            from agent import ActorCritic
            self.net = ActorCritic.load(base)

    def act(self, g, p, rng):
        h0, h1, L, B = counts(g)
        ba = best_action(self.V, h0, h1, L, B, g.turn)
        if self.mode == "pure":
            mask = g.action_mask(p)
            if mask[ba]:
                return ba
            return OTHER if mask[OTHER] else ba
        a = int(self.net.act(g.observe(p), g.action_mask(p), greedy=True)[0])
        if a not in (SELF, OTHER):
            return a                       # 道具操作原样保留
        mask = g.action_mask(p)
        if self.mode == "atk":
            return OTHER if mask[OTHER] else a
        if self.mode == "respect":
            # 只在"没有任何私有信息、也没开锯"时，才否决它的自打
            if a == SELF and g.known[p] is None and not g.saw and mask[OTHER]:
                return OTHER
            return a
        return ba if mask[ba] else a


def make(spec: str):
    """spec: mm_pure / mm_atk / mm_best[@path]"""
    body = spec[2:].lstrip("_")
    base = "runs/big4/agent.pt"
    if "@" in body:
        body, base = body.split("@", 1)
    mode = body or "best"
    return MMAgent(base, mode), f"mm_{mode}" + ("" if mode == "pure" else f"({os.path.basename(base)})")
