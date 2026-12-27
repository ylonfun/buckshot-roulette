"""
画学习曲线
==========
    python plot.py runs/selfplay-20k

读 learning_curve.csv，输出 learning_curve.png。
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load(path: str):
    eps, wr_r, wr_h = [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["winrate_random"]:
                continue
            eps.append(int(row["episode"]))
            wr_r.append(float(row["winrate_random"]))
            wr_h.append(float(row["winrate_heuristic"]))
    return eps, wr_r, wr_h


def main() -> None:
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "runs/selfplay-20k"
    csv_path = os.path.join(run_dir, "learning_curve.csv")
    eps, wr_r, wr_h = load(csv_path)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    ax.plot(eps, wr_r, color="#2563eb", lw=2, label="vs 随机对手")
    ax.plot(eps, wr_h, color="#d97706", lw=2, label="vs 启发式对手")
    ax.axhline(0.5, color="#9ca3af", ls="--", lw=1)
    ax.text(eps[-1], 0.505, "50%", ha="right", va="bottom",
            color="#6b7280", fontsize=9)

    ax.set_xlabel("训练局数（自博弈）")
    ax.set_ylabel("胜率（交替座位，200 局评估）")
    ax.set_title("恶魔轮盘 · Actor-Critic 自博弈学习曲线")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", frameon=False)

    out = os.path.join(run_dir, "learning_curve.png")
    fig.tight_layout()
    fig.savefig(out)
    print(f"saved {out}")

    if wr_h:
        best = max(wr_h)
        last = wr_h[-1]
        print(f"vs 启发式：最终 {last:.3f}，最好 {best:.3f}（第 {eps[wr_h.index(best)]} 局）")


if __name__ == "__main__":
    main()
