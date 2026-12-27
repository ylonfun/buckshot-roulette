"""
对局可视化
==========
把规则引擎的状态画成一个桌面视图，可以看着 AI 一回合合一回合地打。

    python view.py --opp heuristic --delay 600
    python view.py --model runs/selfplay-20k/agent.pt --opp self --delay 300

左侧固定是"模型"，右侧是 random / heuristic / self（同模型自我对打）。
空格暂停，N 开新局，←/→ 调速度。
"""

from __future__ import annotations

import argparse
import random
import tkinter as tk

from agent import ActorCritic
from game import Act, BuckshotGame, MAX_HP
from opponents import OPPONENTS

# 配色
BG = "#12141a"
PANEL = "#1b1f27"
FG = "#e8e6e3"
DIM = "#6b7280"
LIVE = "#d9433f"
BLANK = "#3b4451"
MINE = "#4ea1d3"
THEIRS = "#e0a24e"
ACCENT = "#8b5cf6"

ITEM_LABEL = ["锯", "镜", "烟", "酒", "铐"]
ACT_TEXT = {
    Act.SAW: "装上手锯",
    Act.GLASS: "举起放大镜",
    Act.CIG: "抽一支烟",
    Act.BEER: "拉开啤酒",
    Act.CUFF: "扣上手铐",
    Act.SELF: "朝自己开枪",
    Act.OTHER: "朝对方开枪",
}


class Viewer:
    W, H = 940, 700

    def __init__(self, root: tk.Tk, net: ActorCritic | None,
                 opp_name: str, delay: int, seed: int | None):
        self.root = root
        self.net = net
        self.opp_name = opp_name
        self.delay = delay
        self.paused = False
        self.rng = random.Random(seed)
        self.game: BuckshotGame | None = None
        self.finished_at = None
        self.last_action = ""

        root.title("Buckshot Roulette · 自博弈对局")
        root.configure(bg=BG)
        root.geometry(f"{self.W}x{self.H}+180+100")
        root.resizable(False, False)

        self.canvas = tk.Canvas(root, width=self.W, height=self.H,
                                bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.log_text = tk.Text(root, height=6, bg=PANEL, fg=DIM,
                                font=("Microsoft YaHei UI", 9),
                                borderwidth=0, highlightthickness=0)
        self.log_text.place(x=24, y=self.H - 180, width=self.W - 48, height=150)

        root.bind("<space>", self.toggle_pause)
        root.bind("<n>", lambda e: self.new_game())
        root.bind("<Left>", lambda e: self.set_delay(self.delay + 100))
        root.bind("<Right>", lambda e: self.set_delay(max(80, self.delay - 100)))

        self.new_game()
        root.after(self.delay, self.tick)

    # ------------------------------------------------------------------
    def set_delay(self, ms: int):
        self.delay = ms
        self.draw()

    def toggle_pause(self, _evt=None):
        self.paused = not self.paused
        self.draw()

    def new_game(self):
        self.game = BuckshotGame(rng=self.rng)
        self.finished_at = None
        self.last_action = ""
        self.log_text.delete("1.0", "end")
        self.draw()

    # ------------------------------------------------------------------
    def bot_action(self, seat: int) -> int:
        g = self.game
        p = g.turn
        if seat == 0 and self.net is not None:
            return self.net.act(g.observe(p), g.action_mask(p), greedy=True)[0]
        if self.opp_name == "self" and self.net is not None:
            return self.net.act(g.observe(p), g.action_mask(p), greedy=True)[0]
        return OPPONENTS[self.opp_name](g, p, self.rng)

    def tick(self):
        if not self.paused and self.game and not self.game.done:
            g = self.game
            a = self.bot_action(0 if g.turn == 0 else 1)
            before = len(g.log)
            self.last_action = ACT_TEXT[Act(a)]
            g.step(a)
            for line in g.log[before:]:
                self.log_text.insert("end", line + "\n")
                self.log_text.see("end")
            self.draw()

        if self.game and self.game.done and self.finished_at is None:
            self.finished_at = self.root.tk.call("clock", "milliseconds")

        self.root.after(self.delay, self.tick)

    # ------------------------------------------------------------------
    def draw(self):
        c = self.canvas
        g = self.game
        c.delete("all")

        # 标题
        c.create_text(24, 26, text="BUCKSHOT ROULETTE", anchor="w",
                      fill=ACCENT, font=("Consolas", 15, "bold"))
        c.create_text(self.W - 24, 26, text="空格暂停 · N 新局 · ←→ 调速",
                      anchor="e", fill=DIM, font=("Microsoft YaHei UI", 9))

        # 双方面板
        self.draw_player(0, 56, MINE, "模型 Agent", g)
        self.draw_player(1, 200, THEIRS,
                         {"random": "随机对手", "heuristic": "启发式对手",
                          "self": "同模型"}[self.opp_name], g)

        # 弹仓
        self.draw_shotgun(g)

        # 中央动作提示
        if g.done:
            if g.winner == 0:
                msg, color = "模型 获胜", MINE
            elif g.winner == 1:
                msg, color = "对手 获胜", THEIRS
            else:
                msg, color = "平局", DIM
        else:
            msg = f"当前行动：{'模型' if g.turn == 0 else '对手'} · {self.last_action}"
            color = FG
        c.create_text(self.W // 2, 486, text=msg, fill=color,
                      font=("Microsoft YaHei UI", 17, "bold"))

        if self.paused and not g.done:
            c.create_text(self.W // 2, 516, text="已暂停", fill=ACCENT,
                          font=("Microsoft YaHei UI", 10))

    def draw_player(self, seat: int, y: int, color: str, name: str, g: BuckshotGame):
        c = self.canvas
        x0, w = 24, self.W - 48
        c.create_rectangle(x0, y, x0 + w, y + 130, fill=PANEL, outline="")
        c.create_text(x0 + 18, y + 22, text=name, anchor="w", fill=color,
                      font=("Microsoft YaHei UI", 13, "bold"))

        # 血条：7 格
        for i in range(MAX_HP):
            filled = i < g.hp[seat]
            bx = x0 + 18 + i * 46
            c.create_rectangle(bx, y + 40, bx + 38, y + 68,
                               fill=color if filled else BLANK, outline="")
        c.create_text(x0 + 18 + MAX_HP * 46 + 10, y + 54,
                      text=f"{g.hp[seat]} / {MAX_HP}", anchor="w", fill=DIM,
                      font=("Consolas", 12))

        # 道具
        c.create_text(x0 + 18, y + 92, text="道具", anchor="w", fill=DIM,
                      font=("Microsoft YaHei UI", 9))
        ix = x0 + 66
        any_item = False
        for i, n in enumerate(g.items[seat]):
            if n > 0:
                any_item = True
                c.create_rectangle(ix, y + 80, ix + 30, y + 104,
                                   fill="#2a3340", outline="")
                c.create_text(ix + 15, y + 92, text=ITEM_LABEL[i],
                              fill=FG, font=("Microsoft YaHei UI", 9))
                if n > 1:
                    c.create_text(ix + 26, y + 84, text=str(n), fill=color,
                                  font=("Consolas", 8, "bold"))
                ix += 36
        if not any_item:
            c.create_text(x0 + 66, y + 92, text="空", anchor="w", fill=DIM,
                          font=("Microsoft YaHei UI", 9))

        # 状态标记
        flags = []
        if g.cuffed[seat]:
            flags.append("被铐")
        if g.turn == seat and not g.done:
            flags.append("行动中")
        if flags:
            c.create_text(x0 + w - 18, y + 22, text=" · ".join(flags), anchor="e",
                          fill=ACCENT, font=("Microsoft YaHei UI", 10, "bold"))

    def draw_shotgun(self, g: BuckshotGame):
        c = self.canvas
        base_y = 392
        c.create_text(24, base_y - 34, text="弹仓", anchor="w", fill=DIM,
                      font=("Microsoft YaHei UI", 9))

        # 剩余子弹序列：未知的一律画成问号块，已知的才上色
        remaining = len(g.shells) - g.idx
        bx = 70
        for i in range(remaining):
            actual = g.shells[g.idx + i]
            revealed = (i == 0 and g.known[g.turn] is not None)
            if revealed:
                fill = LIVE if actual else BLANK
                txt = "实" if actual else "空"
                fg = "#fff" if actual else DIM
            else:
                fill = "#252b35"
                txt = "?"
                fg = DIM
            c.create_rectangle(bx, base_y - 20, bx + 34, base_y + 14,
                               fill=fill, outline="#0d0f13")
            c.create_text(bx + 17, base_y - 3, text=txt, fill=fg,
                          font=("Microsoft YaHei UI", 9))
            bx += 40

        if g.saw:
            c.create_text(bx + 16, base_y - 3, text="锯×2", fill=LIVE,
                          font=("Microsoft YaHei UI", 10, "bold"))

        c.create_text(24, base_y + 40,
                      text=f"实弹 {g.live_left()}  ·  空弹 {g.blank_left()}  ·  "
                           f"剩余 {g.remaining} 发  ·  实弹概率 "
                           f"{(g.live_left()/g.remaining if g.remaining else 0):.2f}",
                      anchor="w", fill=DIM, font=("Consolas", 10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="")
    ap.add_argument("--opp", type=str, default="heuristic",
                    choices=["random", "heuristic", "self"])
    ap.add_argument("--delay", type=int, default=600, help="每步毫秒数")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    net = ActorCritic.load(args.model) if args.model else None
    if net is None and args.opp == "self":
        print("self 模式需要 --model")
        return

    root = tk.Tk()
    Viewer(root, net, args.opp, args.delay, args.seed)
    root.mainloop()


if __name__ == "__main__":
    main()
