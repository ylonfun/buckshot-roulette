"""侦察实验：给一个陌生对手几十步，能把他认到多准？

做法：
1. 造 40 个随机风格的对手（6 维连续风格量），每人跟现役网络打 6 局；
2. 记录他们的每一步（局面 → 动作），只用前面 K 步做特征；
3. 用岭回归从行为特征反推 6 维风格量，看预测与真值的相关；
4. 再算一层实用指标：用反推出来的风格去选最像的预设，命中率多少。
"""
import random
import sys
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from agent import ActorCritic
from archetypes import Style, StyleBot, PRESETS, random_style
from game import BuckshotGame, N_ACTIONS, Act


N_STYLES = 40
GAMES = 6
FEAT_DIM = N_ACTIONS + 8          # 动作直方图 + 8 个局面统计


def play_and_log(style: Style, net, seed: int):
    """风格机器人坐 0 号位，网络坐 1 号位，返回 (特征行, 动作序列)。"""
    rng = random.Random(seed)
    bot = StyleBot(style, seed=seed + 1)
    rows = []
    for _ in range(GAMES):
        g = BuckshotGame(rng=rng)
        guard = 0
        while not g.done and guard < 500:
            guard += 1
            p = g.turn
            if p == 0:
                legal = g.legal_actions(0)
                r = max(0, len(g.shells) - g.idx)
                pl = g.p_next_live(0)
                known = 1.0 if (g.known[0] is not None or any(k == g.idx for k in g.phone[0])) else 0.0
                a = bot.act(g, 0)
                rows.append({
                    "a": a, "pl": pl, "known": known, "r": r,
                    "nlegal": len(legal),
                    "items": sum(g.items[0]), "hp": g.hp[0], "hp_opp": g.hp[1],
                    "cuffed": float(g.cuffed[1]),
                })
                g.step(int(a))
            else:
                with torch.no_grad():
                    x = torch.tensor([g.observe(1)], dtype=torch.float32)
                    m = torch.tensor([g.action_mask(1)], dtype=torch.bool)
                    lo, _ = net(x)
                g.step(int(lo.masked_fill(~m, -1e9).argmax().item()))
    return rows


def featurize(rows, k: int):
    rows = rows[:k]
    n = max(len(rows), 1)
    hist = np.zeros(N_ACTIONS)
    for r in rows:
        hist[r["a"]] += 1
    hist /= n
    pl = np.array([r["pl"] for r in rows]) if rows else np.zeros(1)
    known = np.array([r["known"] for r in rows]) if rows else np.zeros(1)
    # 关键风格信号：概率高时打人、概率低时打人、已知时打人
    hi = [r["a"] == Act.OTHER for r in rows if r["pl"] > 0.6 and not r["known"]]
    lo = [r["a"] == Act.OTHER for r in rows if r["pl"] < 0.4 and not r["known"]]
    kn = [r["a"] == Act.OTHER for r in rows if r["known"]]
    inv = [r["a"] == Act.INV for r in rows if r["nlegal"] > 2]
    misc = np.array([
        float(np.mean(hi)) if hi else 0.5,
        float(np.mean(lo)) if lo else 0.5,
        float(np.mean(kn)) if kn else 0.5,
        float(np.mean(inv)) if inv else 0.0,
        float(np.mean([r["items"] for r in rows])) if rows else 0.0,
        float(np.mean(pl)), float(np.mean(known)),
        float(np.mean([r["nlegal"] for r in rows])) if rows else 0.0,
    ])
    return np.concatenate([hist, misc])


def main():
    net = ActorCritic.load(r"runs/big4/agent.pt").eval()
    rng = random.Random(2026)
    styles = [random_style(rng) for _ in range(N_STYLES)]
    logs, ys = [], []
    for i, st in enumerate(styles):
        rows = play_and_log(st, net, seed=7000 + i)
        logs.append(rows)
        ys.append(st.vec())
        if (i + 1) % 10 == 0:
            print(f"  采样 {i+1}/{N_STYLES} 个对手", flush=True)
    Y = np.array(ys)

    print("\nK 步   特征相关(6 维平均)   最像预设命中率")
    for k in (30, 80, 200, 400, 800):
        X = np.array([featurize(r, k) for r in logs])
        # 交叉验证的岭回归（留一折）
        pred = np.zeros_like(Y)
        idx = np.arange(len(X))
        rng2 = np.random.default_rng(0)
        folds = np.array_split(rng2.permutation(idx), 5)
        for f in folds:
            tr = np.setdiff1d(idx, f)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xtr = (X[tr] - mu) / sd
            Xte = (X[f] - mu) / sd
            A = Xtr.T @ Xtr + 3.0 * np.eye(Xtr.shape[1])
            W = np.linalg.solve(A, Xtr.T @ Y[tr])
            pred[f] = Xte @ W
        corr = [float(np.corrcoef(pred[:, d], Y[:, d])[0, 1]) for d in range(6)]
        # 最像预设命中率
        P = np.array([p.vec() for p in PRESETS.values()])
        names = list(PRESETS)
        hit = 0
        for i in range(len(Y)):
            true_best = names[int(np.argmin(((P - Y[i]) ** 2).sum(1)))]
            pred_best = names[int(np.argmin(((P - pred[i]) ** 2).sum(1)))]
            hit += (true_best == pred_best)
        print(f"{k:4d}   {np.mean(corr):.2f}  "
              f"[{' '.join(f'{c:.2f}' for c in corr)}]   {hit/len(Y):.2f}")


if __name__ == "__main__":
    main()

