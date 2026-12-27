"""
蒙特卡洛前瞻（预-AlphaGo 那一版：搜索 + 启发式 rollout 估值）
=============================================================
为什么另起一条：此前三层搜索（一层精确期望 / 两层 / 确定化 PUCT）都用**网络**当叶子估值，
而价值头实测 AUC 0.73、系统偏保守 0.49，误差沿深度放大，于是越搜越差。
这里把叶子估值换成"用规则专家把这一局打完"，估值不带网络偏差。

做法：
    对所有合法动作 a
        对每一个与我观测一致的牌堆排列（最多 k 个）
            还原 → 设定排列 → 走 a → 双方都用 expert_opp 打到底 → 记胜负
    取平均分最高的动作

这是"期望最大化 + rollout"的标准形态。缺点是很慢（一次决策上千步），
所以它只用来验证"估值换对了，搜索到底有没有用"；真要好用，得把它的决策
蒸馏回网络（ExIt）。
"""

from __future__ import annotations

import random

from expert import _arrangements, expert_opp


def rollout_action(g, p: int, k: int = 12, rng: random.Random | None = None):
    rng = rng or random.Random(0)
    legal = g.legal_actions(p)
    if len(legal) == 1:
        return legal[0]

    arrs = _arrangements(g, p)
    if len(arrs) > k:
        idx = list(range(len(arrs)))
        rng.shuffle(idx)
        arrs = [arrs[i] for i in idx[:k]]

    orig = g.snapshot()
    best, best_score = legal[0], -2.0
    for a in legal:
        tot = 0.0
        for shells in arrs:
            g.restore(orig)
            g.shells = list(shells)
            g.step(int(a))
            guard = 0
            while not g.done and guard < 300:
                guard += 1
                g.step(int(expert_opp(g, g.turn, rng)))
            if g.winner == p:
                tot += 1.0
            elif g.winner is None:
                tot += 0.0
            else:
                tot -= 1.0
        sc = tot / max(1, len(arrs))
        if sc > best_score:
            best_score, best = sc, a
    g.restore(orig)
    return best


class RolloutAgent:
    def __init__(self, k: int = 12):
        self.k = k

    def act(self, g, p, rng):
        return rollout_action(g, p, self.k, rng)
