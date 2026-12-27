"""
AlphaZero 式搜索（不完全信息下：确定化 + PUCT）
================================================
围棋是**完全信息**博弈，所以 AlphaZero 可以直接在一棵树上做 PUCT。
《恶魔轮盘》不是——牌堆顺序只有自己看过的部分才可见，所以标准做法要换成

    对每一个"与我观测一致的牌堆排列"分别建树搜索，再把根节点的访问次数
    跨排列累加，取最多的动作（Perfect-Information Monte Carlo, PIMC）

这跟 AlphaZero 的差别只在"树建在哪个状态上"：AlphaZero 一棵树，这里一组树。
策略/价值的用法完全一样（PUCT 选点 + 网络先验 + 网络估值回传）。

已知偏差（必须写明）：确定化之后，对手在树里"看得见"整副牌，等于高估了对手。
这是 PIMC 的经典缺陷，会让自己的策略偏保守。

用法：
    python _bench.py --agent "runs/vec2/ckpt_300000.pt:mcts" --opp expert --games 200
"""

from __future__ import annotations

import math

import torch

from agent import ActorCritic
from game import BuckshotGame
from solver import possible_shells

C_PUCT = 1.5


class Node:
    __slots__ = ("snap", "prior", "N", "W", "children", "expanded", "to_move", "legal")

    def __init__(self, snap, prior, to_move):
        self.snap = snap
        self.prior = prior
        self.N = 0
        self.W = 0.0
        self.children = {}
        self.expanded = False
        self.to_move = to_move
        self.legal = []


@torch.no_grad()
def _policy_value(net, g, p):
    x = torch.tensor([g.observe(p)], dtype=torch.float32)
    m = torch.tensor([g.action_mask(p)], dtype=torch.bool)
    logits, v = net(x)
    logits = logits.masked_fill(~m, -1e9).squeeze(0)
    probs = torch.softmax(logits, dim=-1).tolist()
    return probs, float(v.item())


def _expand(node, g, net):
    p = g.turn
    probs, v = _policy_value(net, g, p)
    legal = g.legal_actions(p)
    tot = sum(probs[a] for a in legal) or 1.0
    for a in legal:
        node.children[a] = Node(None, probs[a] / tot, p)
    node.legal = legal
    node.expanded = True
    return v


def _value_for(g, node_p):
    if g.winner in (-1, None):
        return 0.0
    return 1.0 if g.winner == node_p else -1.0


def _simulate(node, g, net):
    g.restore(node.snap)
    if g.done:
        return _value_for(g, node.to_move)
    if not node.expanded:
        return _expand(node, g, net)

    best, best_score = None, -1e9
    total = math.sqrt(sum(c.N for c in node.children.values()) + 1e-8)
    for a, ch in node.children.items():
        q = -(ch.W / ch.N) if ch.N else 0.0
        u = C_PUCT * ch.prior * total / (1 + ch.N)
        s = q + u
        if s > best_score:
            best_score, best = s, a
    ch = node.children[best]
    g.step(best)
    if g.done:
        v_child = _value_for(g, ch.to_move)
    else:
        ch.to_move = g.turn
        ch.snap = g.snapshot()
        v_child = _simulate(ch, g, net)
    v = v_child if ch.to_move == node.to_move else -v_child
    node.N += 1
    node.W += v
    return v


def search_action(g, p, net, n_det=4, sims=48, rng=None):
    """确定化 PIMC：几套牌堆排列各搜一棵树，累加根节点访问次数。"""
    if g.turn != p:
        return None
    legal = g.legal_actions(p)
    if len(legal) == 1:
        return legal[0]

    arrs = list(possible_shells(g, p))
    if not arrs:
        arrs = [list(g.shells)]
    if len(arrs) > n_det:
        idx = list(range(len(arrs)))
        if rng is not None:
            rng.shuffle(idx)
        arrs = [arrs[i] for i in idx[:n_det]]

    orig = g.snapshot()
    visits = {a: 0.0 for a in legal}

    for shells in arrs:
        g.restore(orig)
        g.shells = list(shells)
        root = Node(g.snapshot(), 1.0, p)
        _expand(root, g, net)
        for _ in range(sims):
            _simulate(root, g, net)
        # 用访问次数做根节点投票；没访问过的动作用先验兜底
        for a, ch in root.children.items():
            visits[a] += ch.N + 0.05 * ch.prior

    g.restore(orig)
    return max(legal, key=lambda a: visits[a])


class MctsAgent:
    def __init__(self, path: str, n_det: int = 4, sims: int = 48):
        self.net = ActorCritic.load(path)
        self.n_det = n_det
        self.sims = sims

    def act(self, g, p, rng):
        return search_action(g, p, self.net, self.n_det, self.sims, rng)
