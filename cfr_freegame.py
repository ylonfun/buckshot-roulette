"""
无道具子局：精确求解 + 测 Gen5 的可利用度
=========================================
把游戏砍到只剩"打自己 / 打对手"、没有道具、弹仓只公开计数（几实几空）。
这时候没有任何私有信息，胜负只由公开计数决定，所以不需要 CFR——**极小极大 + 期望**就能求精确解。

    V(h0,h1,L,B,turn) = 玩家 0 的胜率
    弹仓打空 -> 按游戏本身的装填分布（3~7 发，实 1~n-1）重抽，接期望

依赖严格递减（每开一枪消耗一发，每中一枪掉一点血），所以按 (血量总和↑, 弹数总和↑) 自底向上填表。

输出两个数：
  1) V*      —— 双方都最优时，先手方胜率
  2) V_gen5  —— Gen5 继续用它的策略、对手换成最优时的胜率
二者之差 = Gen5 在这个子局里的**可利用度**：一个完美对手能白拿多少。

    python cfr_freegame.py
"""

from __future__ import annotations

from agent import ActorCritic
from game import BuckshotGame, MAX_HP

SELF, OTHER = 5, 6
MAXH = MAX_HP
MAXS = 7          # 单次装填最多 7 发

RELOAD = []
for n in range(3, 8):
    for live in range(1, n):
        RELOAD.append((live, n - live, 1.0 / (5 * (n - 1))))

_CACHE = {}


def make_game(h0, h1, L, B, turn):
    g = BuckshotGame(seed=0)
    g.hp = [h0, h1]
    g.shells = [True] * L + [False] * B
    g.idx = 0
    g.items = [[0] * 9, [0] * 9]
    g.saw = False
    g.cuffed = [False, False]
    g.known = [None, None]
    g.phone = [{}, {}]
    g.cuff_used = [False, False]
    g.turn = turn
    g.done = False
    g.winner = -1
    g.steps = 0
    return g


def net_action(net, h0, h1, L, B, turn):
    key = (h0, h1, L, B, turn)
    if key in _CACHE:
        return _CACHE[key]
    g = make_game(h0, h1, L, B, turn)
    a = int(net.act(g.observe(turn), g.action_mask(turn), greedy=True)[0])
    a = a if a in (SELF, OTHER) else SELF
    _CACHE[key] = a
    return a


def build(use_net=False, net=None, net_seat=0, iters=30000, tol=1e-12):
    """值迭代。状态空间 8*8*8*8*2，几百轮就收敛；用 in-place 更新加速。"""
    V = [[[[[0.5, 0.5] for _ in range(MAXS + 1)] for _ in range(MAXS + 1)]
          for _ in range(MAXH + 1)] for _ in range(MAXH + 1)]
    W = [[[[[0.5, 0.5] for _ in range(MAXS + 1)] for _ in range(MAXS + 1)]
          for _ in range(MAXH + 1)] for _ in range(MAXH + 1)]

    def get(h0, h1, L, B, turn):
        if h0 <= 0:
            return 0.0
        if h1 <= 0:
            return 1.0
        return W[h0][h1][L][B][turn]

    for it in range(iters):
        best = 0.0
        for h0 in range(1, MAXH + 1):
            for h1 in range(1, MAXH + 1):
                for turn in (0, 1):
                    W[h0][h1][0][0][turn] = sum(p * W[h0][h1][l][b][turn] for l, b, p in RELOAD)
        for h0 in range(1, MAXH + 1):
            for h1 in range(1, MAXH + 1):
                for total_s in range(1, 2 * MAXS + 1):
                    for L in range(max(0, total_s - MAXS), min(MAXS, total_s) + 1):
                        B = total_s - L
                        if B < 0 or B > MAXS:
                            continue
                        pl = L / (L + B) if L + B > 0 else 0.0
                        for turn in (0, 1):
                            # 打自己：实弹 -> 自己掉血、交回合；空弹 -> 保留回合
                            s_self = 0.0
                            if L > 0:
                                s_self += pl * (get(h0 - 1, h1, L - 1, B, 1 - turn) if turn == 0
                                                else get(h0, h1 - 1, L - 1, B, 0))
                            if B > 0:
                                s_self += (1 - pl) * get(h0, h1, L, B - 1, turn)
                            # 打对手：无论实空，回合都交给对方
                            s_other = 0.0
                            if L > 0:
                                s_other += pl * (get(h0, h1 - 1, L - 1, B, 1 - turn) if turn == 0
                                                 else get(h0 - 1, h1, L - 1, B, 0))
                            if B > 0:
                                s_other += (1 - pl) * get(h0, h1, L, B - 1, 1 - turn)
                            if use_net and turn == net_seat:
                                new = s_self if net_action(net, h0, h1, L, B, turn) == SELF else s_other
                            elif turn == 0:
                                new = max(s_self, s_other)
                            else:
                                new = min(s_self, s_other)
                            d = abs(new - W[h0][h1][L][B][turn])
                            if d > best:
                                best = d
                            W[h0][h1][L][B][turn] = new
        W, V = V, W
        if best < tol:
            break
    return V


def qs(V, h0, h1, L, B):
    """先手（turn=0）两个动作的期望值。
    注意：表里 h=0 那一行从未被写入（保持初值 0.5），终端必须单独判，否则会系统性偏向"打自己"。"""

    def G(a, b, l, bb, t):
        if a <= 0:
            return 0.0
        if b <= 0:
            return 1.0
        return V[a][b][l][bb][t]

    pl = L / (L + B) if L + B else 0.0
    s = pl * G(h0 - 1, h1, L - 1, B, 1) + (1 - pl) * G(h0, h1, L, B - 1, 0)
    o = pl * G(h0, h1 - 1, L - 1, B, 1) + (1 - pl) * G(h0, h1, L, B - 1, 1)
    return s, o


def main():
    net = ActorCritic.load("runs/big4/agent.pt")
    V = build()
    VF = build(use_net=True, net=net)

    print("== 双方最优：先手方胜率 ==")
    print(f"  7v7 起始（空仓待装填）：{V[7][7][0][0][0]:.4f}")
    for (h0, h1) in ((3, 3), (5, 5), (7, 7)):
        for (L, B) in ((1, 1), (1, 2), (2, 1), (2, 2), (3, 2), (2, 3)):
            s, o = qs(V, h0, h1, L, B)
            act = "打自己" if s > o else "打对手"
            print(f"  {h0}v{h1} 实{L}空{B}：胜率 {V[h0][h1][L][B][0]:.4f}"
                  f"（打自 {s:.3f} / 打他 {o:.3f} → 最优 {act}）")

    print("\n== Gen5 的可利用度 ==")
    vo = V[7][7][0][0][0]
    vg = VF[7][7][0][0][0]
    print(f"  双方最优：先手 {vo:.4f}")
    print(f"  Gen5 用现策略：{vg:.4f}  → 完美对手拿 {1 - vg:.4f}")
    print(f"  可利用度 = {vo - vg:+.4f}")

    rows = []
    for h0 in range(1, 6):
        for h1 in range(1, 6):
            for L in range(1, 5):
                for B in range(1, 5):
                    s, o = qs(V, h0, h1, L, B)
                    best = SELF if s >= o else OTHER
                    a = net_action(net, h0, h1, L, B, 0)
                    rows.append((h0, h1, L, B, a, best, abs(s - o)))
    n = len(rows)
    agree = sum(1 for r in rows if r[4] == r[5])
    print(f"\n== 先手局面逐点对比 ==\n  共 {n} 个，Gen5 与最优一致 {agree} 个（{agree / n:.1%}）")
    nm = lambda x: "打自己" if x == SELF else "打对手"
    print("  分歧最大的 8 个：")
    for r in sorted(rows, key=lambda x: -x[6])[:8]:
        h0, h1, L, B, a, best, gap = r
        print(f"    {h0}v{h1} 实{L}空{B}：Gen5={nm(a)} 最优={nm(best)} 差 {gap:.3f}")


if __name__ == "__main__":
    main()
