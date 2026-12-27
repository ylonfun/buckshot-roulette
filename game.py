"""
Buckshot Roulette 规则引擎 · v2（9 道具 / 11 动作 / 原始观察）
==============================================================

相对 v1 的三处改动：

1. **道具从 5 种扩到 9 种**，与网页版对齐：手机、逆变器、过期药、肾上腺素。
2. **动作从 7 个扩到 11 个**：新增 7/8/9/10 四个道具动作。
3. **观察从 24 维「手工特征」改成 33 维「原始量」**：
   - 删掉了 live_prob、live_left、blank_left、rem、known_flag 这些由代码算好的中间量；
   - 换成弹仓逐发状态（7 位，未知 / 空 / 实），剩余实弹、条件概率全部让网络自己从序列里学；
   - 道具槽从 5+5 扩到 9+9，新道具变得可见。

观察布局（33 维，全部原始值，不做归一化）
-----------------------------------------
   0      我方 HP（0–7 整数）
   1      对手 HP（0–7 整数）
   2..8   弹仓第 1..7 发：-1 未知 / 0 空弹 / 1 实弹（只含 p 自己通过放大镜、手机得知的）
   9..17  我方 9 种道具数量（0–4 整数）
   18..26 对手 9 种道具数量（0–4 整数）
   27     手锯是否激活 0/1
   28     我方是否被铐 0/1
   29     对手是否被铐 0/1
   30     是否轮到我 0/1
   31     我方本轮手铐是否已用 0/1
   32     对手本轮手铐是否已用 0/1

**不给任何派生量**：剩余实弹数、空弹数、实弹概率、总弹数，全部由网络从第 2..8 位
自己算。之前那版把 `live_prob` 直接算好喂进去，等于把答案提前给它了。
第 2..8 位同时也是 GRU 的输入序列。
"""

from __future__ import annotations

import random
from enum import IntEnum
from typing import Dict, List, Optional, Tuple


class Act(IntEnum):
    """11 个动作，编号与网页版一致。"""

    SAW = 0       # 手锯：下一发实弹伤害翻倍
    GLASS = 1     # 放大镜：私下查看下一发
    CIG = 2       # 香烟：回复 1 点 HP
    BEER = 3      # 啤酒：退出下一发（不发射）
    CUFF = 4      # 手铐：对手跳过下一回合
    SELF = 5      # 朝自己开枪
    OTHER = 6     # 朝对手开枪
    PHONE = 7     # 手机：随机查知弹仓里某一发
    INV = 8       # 逆变器：当前这一发实↔空翻转
    PILL = 9      # 过期药物：五成 +2，五成 -1
    ADR = 10      # 肾上腺素：从对手抢一件道具


N_ACTIONS = 11
N_ITEMS = 9
MAX_HP = 7
MAX_ITEMS = 4
N_SHELL_SLOTS = 7

# 道具槽位常量（与动作号前 5 个重合、后 4 个不同，不要混用）
I_SAW, I_GLASS, I_CIG, I_BEER, I_CUFF = 0, 1, 2, 3, 4
I_PHONE, I_INV, I_PILL, I_ADR = 5, 6, 7, 8

ITEM_NAMES = ("手锯", "放大镜", "香烟", "啤酒", "手铐",
              "手机", "逆变器", "过期药", "肾上腺素")

# 41 维 = 33 原始 + 8 派生；再追加 14 维信念特征（7 槽 P(实) + 7 槽已知标记）
OBS_DIM = 2 + N_SHELL_SLOTS + N_ITEMS * 2 + 6 + 8 + 14   # 55
SCALAR_DIM = 2 + N_ITEMS * 2 + 6 + 8 + 14                # 48


class BuckshotGame:
    """一局恶魔轮盘。双人、零和、不完全信息、有限序贯。"""

    MAX_STEPS = 600

    def __init__(self, seed: Optional[int] = None, rng: Optional[random.Random] = None):
        self.rng = rng if rng is not None else random.Random(seed)

        self.hp: List[int] = [MAX_HP, MAX_HP]
        self.items: List[List[int]] = [[0] * N_ITEMS for _ in range(2)]

        self.shells: List[bool] = []   # True = 实弹
        self.idx: int = 0              # 当前弹仓指针

        self.turn: int = 0
        self.saw: bool = False
        self.cuffed: List[bool] = [False, False]
        self.known: List[Optional[bool]] = [None, None]

        # 手机揭示的弹仓位置：p -> {绝对索引: 是否实弹}
        self.phone: List[Dict[int, bool]] = [{}, {}]

        self.cuff_used: List[bool] = [False, False]

        self.done: bool = False
        self.winner: Optional[int] = None
        self.steps: int = 0

        self.log: List[str] = []

        self._reload(initial=True)

    # ------------------------------------------------------------------
    # 弹仓与道具
    # ------------------------------------------------------------------
    def _reload(self, initial: bool = False) -> None:
        """装填弹仓，并给双方发道具。"""
        n = self.rng.randint(3, 7)
        live = self.rng.randint(1, n - 1)
        self.shells = [True] * live + [False] * (n - live)
        self.rng.shuffle(self.shells)
        self.idx = 0

        self.known = [None, None]
        self.phone = [{}, {}]
        self.cuff_used = [False, False]

        for p in (0, 1):
            self._draw_items(p)

        tag = "初始装填" if initial else "自动重装"
        self.log.append(f"[{tag}] {n} 发（实弹 {live} / 空弹 {n - live}）")

    def _draw_items(self, p: int) -> None:
        for _ in range(2):
            if sum(self.items[p]) >= MAX_ITEMS:
                break
            t = self.rng.randrange(N_ITEMS)
            self.items[p][t] += 1

    # ------------------------------------------------------------------
    # 只读派生量
    # ------------------------------------------------------------------
    @property
    def remaining(self) -> int:
        return len(self.shells) - self.idx

    def live_left(self) -> int:
        return sum(1 for s in self.shells[self.idx:] if s)

    def blank_left(self) -> int:
        return self.remaining - self.live_left()

    def next_shell(self) -> Optional[bool]:
        return self.shells[self.idx] if self.idx < len(self.shells) else None

    # ------------------------------------------------------------------
    # 合法动作
    # ------------------------------------------------------------------
    def legal_actions(self, p: Optional[int] = None) -> List[int]:
        if p is None:
            p = self.turn
        opp = 1 - p
        it = self.items[p]

        acts: List[int] = [Act.SELF, Act.OTHER]

        if it[I_SAW] > 0 and not self.saw:
            acts.append(Act.SAW)
        if it[I_GLASS] > 0 and self.known[p] is None:
            acts.append(Act.GLASS)
        if it[I_CIG] > 0 and self.hp[p] < MAX_HP:
            acts.append(Act.CIG)
        if it[I_BEER] > 0 and self.remaining > 1:
            acts.append(Act.BEER)
        if it[I_CUFF] > 0 and not self.cuffed[opp] and not self.cuff_used[p]:
            acts.append(Act.CUFF)
        if it[I_PHONE] > 0 and self.remaining >= 2:
            acts.append(Act.PHONE)
        if it[I_INV] > 0 and self.remaining > 0:
            acts.append(Act.INV)
        if it[I_PILL] > 0:
            acts.append(Act.PILL)
        if it[I_ADR] > 0 and sum(self.items[opp]) > 0:
            acts.append(Act.ADR)

        return sorted(acts)

    # ------------------------------------------------------------------
    # 单步推进
    # ------------------------------------------------------------------
    def step(self, a: int) -> None:
        if self.done:
            raise RuntimeError("对局已结束")
        if a not in self.legal_actions():
            raise ValueError(f"非法动作: {a}, 合法集合={self.legal_actions()}")

        self.steps += 1
        if self.steps > self.MAX_STEPS:
            self.done = True
            self.winner = -1
            return

        p = self.turn
        opp = 1 - p
        a = Act(a)

        # ---- 道具类动作：不消耗回合 ----
        if a == Act.SAW:
            self.items[p][I_SAW] -= 1
            self.saw = True
            self.log.append(f"P{p} 使用手锯")

        elif a == Act.GLASS:
            self.items[p][I_GLASS] -= 1
            self.known[p] = self.next_shell()
            self.log.append(f"P{p} 使用放大镜")

        elif a == Act.CIG:
            self.items[p][I_CIG] -= 1
            self.hp[p] = min(MAX_HP, self.hp[p] + 1)
            self.log.append(f"P{p} 使用香烟 → HP {self.hp[p]}")

        elif a == Act.BEER:
            self.items[p][I_BEER] -= 1
            ejected = self.shells[self.idx]
            self.idx += 1
            self.known = [None, None]
            self.log.append(f"P{p} 使用啤酒，退出一发{'实弹' if ejected else '空弹'}")
            self._after_ammo_change(p)
            return

        elif a == Act.CUFF:
            self.items[p][I_CUFF] -= 1
            self.cuffed[opp] = True
            self.cuff_used[p] = True
            self.log.append(f"P{p} 使用手铐")

        elif a == Act.PHONE:
            self.items[p][I_PHONE] -= 1
            span = self.remaining
            pos = self.idx + self.rng.randrange(span)
            val = self.shells[pos]
            self.phone[p][pos] = val
            self.log.append(f"P{p} 使用手机（第 {pos - self.idx + 1} 发）")

        elif a == Act.INV:
            self.items[p][I_INV] -= 1
            if self.idx < len(self.shells):
                self.shells[self.idx] = not self.shells[self.idx]
                # 逆变器是公开动作：实的变空、空的变实。而剩余实/空发数一直是公开量，
                # 一比就知道这一发变成了什么，所以直接写进双方的 known。
                # （以前只翻转"原本就知道"的那个人，其余留 None，网络拿到的下一发概率
                #   就会是 lv/rem 这类和真相矛盾的数，容易出离谱决策。）
                for i in range(len(self.known)):
                    self.known[i] = self.shells[self.idx]
                for arr in self.phone:
                    if self.idx in arr:
                        arr[self.idx] = self.shells[self.idx]
            self.log.append(f"P{p} 使用逆变器")

        elif a == Act.PILL:
            self.items[p][I_PILL] -= 1
            if self.rng.random() < 0.5:
                before = self.hp[p]
                self.hp[p] = min(MAX_HP, self.hp[p] + 2)
                self.log.append(f"P{p} 吃过期药，居然有效 +{self.hp[p] - before}")
            else:
                self.hp[p] = max(0, self.hp[p] - 1)
                self.log.append(f"P{p} 吃过期药，过期了 -1")
                if self.hp[p] <= 0:
                    self.done = True
                    self.winner = opp
                    return

        elif a == Act.ADR:
            self.items[p][I_ADR] -= 1
            pool = [(o, i) for o in (opp,) for i, n in enumerate(self.items[o]) for _ in range(n)]
            if pool:
                o, slot = pool[self.rng.randrange(len(pool))]
                self.items[o][slot] -= 1
                self.items[p][slot] += 1
                self.log.append(f"P{p} 使用肾上腺素，抢走{ITEM_NAMES[slot]}")

        # ---- 射击类动作 ----
        elif a in (Act.SELF, Act.OTHER):
            target = p if a == Act.SELF else opp
            shell = self.shells[self.idx]
            self.idx += 1

            dmg = 0
            if shell:
                dmg = 2 if self.saw else 1
                self.hp[target] = max(0, self.hp[target] - dmg)
                self.saw = False   # 锯子只被实弹消耗；空弹（无论打谁）不消耗

            self.known = [None, None]

            who = "自己" if target == p else "对手"
            self.log.append(
                f"P{p} 朝{who}开枪 → {'实弹' if shell else '空弹'}"
                f"{' (-2 HP)' if dmg == 2 else (' (-1 HP)' if dmg == 1 else '')}"
            )

            if self.hp[target] <= 0:
                self.done = True
                self.winner = 1 - target
                return

            self._after_ammo_change(p)

            if a == Act.SELF and not shell:
                return
            if self.cuffed[opp]:
                self.cuffed[opp] = False
                self.log.append(f"P{opp} 被手铐跳过回合")
                return
            self.turn = opp

        else:  # pragma: no cover
            raise ValueError(a)

    def _after_ammo_change(self, actor: int) -> bool:
        # 官方规则是"弹仓打空才重装"。以前按"实弹打光"判定，正常情况两者等价；
        # 但逆变器能把最后一发实弹翻成空弹，此时剩余全是空弹、实弹为 0，
        # 按实弹数判定就会半仓重装，还让逆变的人先开新仓——那是个漏洞。
        if self.remaining == 0 and not self.done:
            self._reload()
            return True
        return False

    # ------------------------------------------------------------------
    # 观察编码
    # ------------------------------------------------------------------
    @staticmethod
    def obs_dim() -> int:
        return OBS_DIM

    def shell_slots(self, p: int) -> List[float]:
        """p 视角下弹仓前 7 发的状态：-1 未知 / 0 空 / 1 实。

        注：弹仓最多 7 发，"已无弹"和"未知"目前都用 -1 表示。曾试过用 -2
        区分二者（让网络能数出剩余发数），行为克隆的 CE 只从 0.579 降到 0.543，
        对胜率无明显影响，且要连带改网页 observe 与前向，收益不抵成本，已回滚。
        """
        out: List[float] = []
        for i in range(N_SHELL_SLOTS):
            j = self.idx + i
            if j >= len(self.shells):
                out.append(-1.0)
            elif j in self.phone[p]:
                out.append(1.0 if self.phone[p][j] else 0.0)
            elif i == 0 and self.known[p] is not None:
                out.append(1.0 if self.known[p] else 0.0)
            else:
                out.append(-1.0)
        return out

    def p_next_live(self, p: int) -> float:
        """p 视角下"下一发是实弹"的概率。已知就直接给答案，否则用剩余比。"""
        if self.known[p] is not None:
            return 1.0 if self.known[p] else 0.0
        j = self.idx
        if j in self.phone[p]:
            return 1.0 if self.phone[p][j] else 0.0
        rem = len(self.shells) - self.idx
        return (self.live_left() / rem) if rem > 0 else 0.0

    def belief_vec(self, p: int) -> List[float]:
        """14 维信念特征：7 个槽位各自的 P(实弹) + 7 个槽位"我是否已知"。

        信息不完全博弈里，真正的状态不是我看到的牌，而是"我对弹仓的后验"。
        前 7 维给后验（已知位就是 0/1，未知位取剩余实弹比），后 7 维给这份
        后验的信息量（知道 / 不知道），让网络能区分"真的 50%"和"瞎猜的 50%"。
        """
        n = len(self.shells)
        rem = max(0, n - self.idx)
        known_pos = dict(self.phone[p])
        if self.known[p] is not None and self.idx < n:
            known_pos[self.idx] = bool(self.known[p])
        known_cnt = sum(1 for j in range(self.idx, n) if j in known_pos)
        known_live = sum(1 for j in range(self.idx, n) if known_pos.get(j) is True)
        unknown = rem - known_cnt
        q = ((self.live_left() - known_live) / unknown) if unknown > 0 else 0.0
        probs: List[float] = []
        marks: List[float] = []
        for i in range(N_SHELL_SLOTS):
            j = self.idx + i
            if j >= n:
                probs.append(0.0)
                marks.append(0.0)
            elif j in known_pos:
                probs.append(1.0 if known_pos[j] else 0.0)
                marks.append(1.0)
            else:
                probs.append(q)
                marks.append(0.0)
        return probs + marks

    def derive(self, p: int) -> List[float]:
        """8 维派生量。

        刻意加上来的一步：v2 当时把这类量全部删掉，赌"网络自己从弹仓序列里
        归纳"。事后画像证明没归约出来——实弹概率从 0.2 涨到 0.9，它打对手
        的比例只从 35% 动到 55%，等于没在用这条信息。既然归纳失败，就把
        界面上一眼能看出的量直接喂进去，网络只负责定价。
        """
        opp = 1 - p
        rem = max(0, len(self.shells) - self.idx)
        live = self.live_left()
        blank = rem - live
        mult = 2 if self.saw else 1
        dmg = live * mult
        return [
            self.p_next_live(p),                      # 下一发实弹概率
            float(live),                              # 剩余实弹
            float(blank),                             # 剩余空弹
            float(rem),                               # 剩余弹数
            float(self.hp[p] - self.hp[opp]),         # 净血量
            float(dmg),                               # 本回合理论最大输出
            1.0 if dmg >= self.hp[p] else 0.0,        # 对手能否一波打死我
            1.0 if dmg >= self.hp[opp] else 0.0,      # 我能否一波打死对手
        ] + self.belief_vec(p)

    def observe(self, p: int) -> List[float]:
        """玩家 p 视角的 41 维观察：33 维原始量 + 8 维派生量。

        前 33 维仍是"界面上原本就显示的量"；后 8 维是界面上一眼能算出的
        汇总量（剩余实/空、下一发概率、双方最大输出）。加它们的原因是实测：
        纯原始量下网络学不出"概率越高越该打对手"，策略对实弹概率几乎不敏感。
        """
        opp = 1 - p
        obs = [float(self.hp[p]), float(self.hp[opp])]
        obs += self.shell_slots(p)
        obs += [float(v) for v in self.items[p]]
        obs += [float(v) for v in self.items[opp]]
        obs += [
            1.0 if self.saw else 0.0,
            1.0 if self.cuffed[p] else 0.0,
            1.0 if self.cuffed[opp] else 0.0,
            1.0 if self.turn == p else 0.0,
            1.0 if self.cuff_used[p] else 0.0,
            1.0 if self.cuff_used[opp] else 0.0,
        ]
        obs += self.derive(p)
        return obs

    def action_mask(self, p: Optional[int] = None) -> List[bool]:
        legal = set(self.legal_actions(p))
        return [(i in legal) for i in range(N_ACTIONS)]

    # ------------------------------------------------------------------
    # 状态快照：CFR 遍历时需要频繁回滚
    # ------------------------------------------------------------------
    def snapshot(self) -> tuple:
        return (
            tuple(self.hp),
            tuple(tuple(row) for row in self.items),
            tuple(self.shells), self.idx, self.turn, self.saw,
            tuple(self.cuffed), tuple(self.known),
            tuple(tuple(sorted(d.items())) for d in self.phone),
            tuple(self.cuff_used), self.done, self.winner, self.steps,
            self.rng.getstate(),
        )

    def restore(self, snap: tuple) -> None:
        (hp, items, shells, idx, turn, saw,
         cuffed, known, phone, cuff_used, done, winner, steps, rng_state) = snap
        self.hp = list(hp)
        self.items = [list(row) for row in items]
        self.shells = list(shells)
        self.idx = idx
        self.turn = turn
        self.saw = saw
        self.cuffed = list(cuffed)
        self.known = list(known)
        self.phone = [dict(d) for d in phone]
        self.cuff_used = list(cuff_used)
        self.done = done
        self.winner = winner
        self.steps = steps
        self.rng.setstate(rng_state)


# ----------------------------------------------------------------------
if __name__ == "__main__":
    import statistics
    import time

    N = 20000
    t0 = time.time()
    lengths, winners = [], [0, 0, 0]

    for g in range(N):
        game = BuckshotGame(seed=g)
        while not game.done:
            game.step(game.rng.choice(game.legal_actions()))

        assert game.hp[0] >= 0 and game.hp[1] >= 0, "HP 出现负值"
        assert game.hp[0] == 0 or game.hp[1] == 0 or game.winner == -1, "结束但双方都活着"
        assert sum(game.items[0]) <= MAX_ITEMS and sum(game.items[1]) <= MAX_ITEMS, "背包超限"
        assert 0 <= game.idx <= len(game.shells), "弹仓指针越界"
        o = game.observe(0)
        assert len(o) == OBS_DIM, f"观察维度错误 {len(o)}"

        lengths.append(game.steps)
        if game.winner == -1:
            winners[2] += 1
        else:
            winners[game.winner] += 1

    dt = time.time() - t0
    print(f"跑完 {N} 局，用时 {dt:.2f}s → {N/dt:,.0f} 局/秒")
    print(f"先手胜 {winners[0]}  后手胜 {winners[1]}  超时 {winners[2]}")
    print(f"先手胜率 {winners[0]/N:.3f}")
    print(f"平均步数 {statistics.mean(lengths):.1f}  中位 {statistics.median(lengths)}  "
          f"最长 {max(lengths)}")
    print(f"观察维度 {OBS_DIM}（标量 {SCALAR_DIM} + 弹仓序列 {N_SHELL_SLOTS}）")
    print("全部不变量通过 ✓")
