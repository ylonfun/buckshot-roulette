"""
命令行对战
==========
人机对局，用来直观检验训练出来的策略是不是真的会玩。

    python play.py --opp heuristic
    python play.py --model runs/base/agent.pt --seat 0
"""

from __future__ import annotations

import argparse
import random

from agent import ActorCritic
from game import Act, BuckshotGame, MAX_HP, N_ITEMS
from opponents import OPPONENTS

ITEM_NAMES = ["手锯", "放大镜", "香烟", "啤酒", "手铐"]
ACT_NAMES = {
    Act.SAW: "用手锯（下一发实弹伤害翻倍）",
    Act.GLASS: "用放大镜（偷看下一发）",
    Act.CIG: "抽香烟（回 1 血）",
    Act.BEER: "开啤酒（退出下一发）",
    Act.CUFF: "上手铐（对手跳过下一回合）",
    Act.SELF: "朝自己开枪",
    Act.OTHER: "朝对手开枪",
}


def hp_bar(hp: int) -> str:
    return "♥" * hp + "·" * (MAX_HP - hp)


def render(game: BuckshotGame, human: int):
    me, opp = human, 1 - human
    print()
    print("=" * 56)
    print(f"  你     {hp_bar(game.hp[me])}  {game.hp[me]}")
    print(f"  对手   {hp_bar(game.hp[opp])}  {game.hp[opp]}")
    print("-" * 56)
    print("  你的道具: " + ("、".join(
        f"{ITEM_NAMES[i]}x{game.items[me][i]}"
        for i in range(N_ITEMS) if game.items[me][i]) or "无"))
    print("  对手道具: " + ("、".join(
        f"{ITEM_NAMES[i]}x{game.items[opp][i]}"
        for i in range(N_ITEMS) if game.items[opp][i]) or "无"))
    print(f"  弹仓: 实弹 {game.live_left()} / 空弹 {game.blank_left()} "
          f"（共 {game.remaining} 发）")
    if game.saw:
        print("  ⚠ 手锯已激活，下一发实弹翻倍")
    if game.known[me] is not None:
        print(f"  你已知下一发: {'实弹' if game.known[me] else '空弹'}")
    if game.cuffed[me]:
        print("  ⚠ 你被铐住了")
    if game.cuffed[1 - me]:
        print("  ⚠ 对手被铐住了")
    print("=" * 56)


def ask_human(game: BuckshotGame, p: int) -> int:
    legal = game.legal_actions(p)
    mapping = {}
    print()
    for idx, a in enumerate(legal, 1):
        mapping[str(idx)] = a
        print(f"  [{idx}] {ACT_NAMES[Act(a)]}")
    while True:
        s = input("  选择编号 > ").strip()
        if s in mapping:
            return mapping[s]
        print("  输入无效，重试")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="", help="训练好的 agent.pt；留空则用规则对手")
    ap.add_argument("--opp", type=str, default="heuristic", choices=list(OPPONENTS))
    ap.add_argument("--seat", type=int, default=0, help="你是先手(0)还是后手(1)")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    game = BuckshotGame(rng=rng)
    human = args.seat

    if args.model:
        net = ActorCritic.load(args.model)
        print(f"已加载模型: {args.model}")
        bot = lambda g, p: net.act(g.observe(p), g.action_mask(p), greedy=True)[0]
        bot_name = "Actor-Critic"
    else:
        bot = lambda g, p: OPPONENTS[args.opp](g, p, rng)
        bot_name = args.opp

    print(f"你 vs {bot_name}，你是{'先' if human == 0 else '后'}手")

    while not game.done:
        p = game.turn
        render(game, human)
        if p == human:
            a = ask_human(game, p)
        else:
            a = bot(game, p)
            print(f"  对手行动: {ACT_NAMES[Act(a)]}")
        before = len(game.log)
        game.step(a)
        for line in game.log[before:]:
            print(f"    · {line}")

    print()
    if game.winner == human:
        print("  ★ 你赢了")
    elif game.winner == -1:
        print("  平局（超时）")
    else:
        print("  ✗ 你输了")


if __name__ == "__main__":
    main()
