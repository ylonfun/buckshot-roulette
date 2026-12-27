"""生成"关键状态"示范数据：只保留已知下一发弹种的局面。

为什么要单独挑这一小撮：这 5% 左右的状态里，规则打法是严格占优的
（已知空弹→打自己保留回合，已知实弹→有锯先锯再打对手），
而网络恰恰在这里学成 0%。全局 BC 会把整个策略锁死在规则打法上（实测
vs 规则只有 0.067），只锚定关键子集才不会。

输出：runs/anchor_key.pt  -> {"obs","mask","act"}，约几万条。
"""
import os
import random

import torch

from _me_vs_ai import my_act
from bc_pretrain import gen_data

OUT = "runs/anchor_key.pt"


def main():
    rng = random.Random(2026)
    O, M, A, R = gen_data(8000, rng, mix_heur=0.5)
    # obs[:, 2] = 弹仓第 0 槽：0 已知空 / 1 已知实 / -1 未知
    key = (O[:, 2] == 0.0) | (O[:, 2] == 1.0)
    obs, mask, act = O[key], M[key], A[key]
    os.makedirs("runs", exist_ok=True)
    torch.save({"obs": obs, "mask": mask, "act": act}, OUT)

    n = obs.shape[0]
    print(f"总样本 {O.shape[0]:,}，关键子集 {n:,}（{n / O.shape[0]:.1%}）")
    for a, name in enumerate(["装锯", "放大镜", "香烟", "啤酒", "手铐",
                              "打自己", "打对手", "手机", "逆变器", "过期药", "肾上腺素"]):
        c = int((act == a).sum())
        if c:
            print(f"  {name:>5}: {c:>6}（{c / n:.1%}）")
    print(f"→ {OUT}")


if __name__ == "__main__":
    main()
