"""
Actor-Critic 智能体 · v2（GRU + 残差 + Dropout）
================================================

结构（输入 33 维原始观察，动作 11 个）：

    标量 26 维 ──► Linear(26→96) ──► ReLU ─┐
                                            ├─► Linear(128→96) ─► ReLU ─► Dropout
    弹仓序列 7×2 ─► GRU(2→32) ─► h_T ──────┘         │
                                                      ├─► ResBlock ×2
                                                      │       │
                                                      ├─► 策略头 11
                                                      └─► 价值头 1

三处刻意的设计取舍：

1. **弹仓交给 GRU，不交给人手算的计数**。v1 直接喂 `live_left`、`live_prob`，
   等于把答案提前算好；v2 只给 7 个位置的状态（未知 / 空 / 实），
   让网络自己从序列里归纳出"还剩几发实弹、下一发多大概率"。
2. **残差**：两个 96 维残差块，让梯度能直通，深度加上去也不退化。
3. **Dropout 0.1**：只在训练时开，抑制自博弈里对固定对手的过拟合。

参数量约 5.7 万。刻意控制在这个量级——单局三十来步、每代几千局，
再大就是纯过拟合。
"""

from __future__ import annotations

import os
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.distributions import Categorical

from game import OBS_DIM, SCALAR_DIM, N_SHELL_SLOTS, N_ACTIONS


class ResBlock(nn.Module):
    """Linear → ReLU → Dropout → Linear，加回输入再激活。"""

    def __init__(self, hidden: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))


def pad_scalar(sd: dict, scalar_dim: int = SCALAR_DIM) -> dict:
    """把旧权重的标量分支右侧补零，对齐到新的观察维度。

    obs 的派生量是**追加在末尾**的，所以旧的第 26 列以后就是新加的那 8 维：
    右补零等价于"暂时不看这 8 个数"。这样旧权重还能直接跑评测，
    也能当新网络的热启动起点（不是随机初始化，省几万局）。
    """
    w = sd.get("scalar.0.weight")
    if w is not None and w.shape[1] < scalar_dim:
        pad = torch.zeros(w.shape[0], scalar_dim - w.shape[1])
        sd = dict(sd)
        sd["scalar.0.weight"] = torch.cat([w, pad], dim=1)
    return sd


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, n_actions: int = N_ACTIONS,
                 hidden: int = 96, gru: int = 32, depth: int = 2,
                 dropout: float = 0.1, use_gru: bool = True,
                 use_patch: bool = False):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden = hidden
        self.use_gru = use_gru
        # "已知下一发是空弹，就打自己"这条规则补丁。网络自己学不会（自博弈里
        # 没有选择压力，见 README「结构性盲点」），网页端一直靠 JS 补丁兜着。
        # 打开它，Python 侧的评估口径才和线上 AI 一致。
        self.use_patch = use_patch

        # 标量分支：HP(2) + 道具(9+9) + 状态位(6)
        self.scalar = nn.Sequential(nn.Linear(SCALAR_DIM, hidden), nn.ReLU())

        # 弹仓序列分支：每一位输入 (状态值, 相对位置)
        self.shell_gru = nn.GRU(input_size=2, hidden_size=gru, batch_first=True)
        # 关闭 GRU 时的对照分支：同样把 7×2 拍平后用一层 MLP 读
        self.shell_mlp = nn.Sequential(nn.Linear(N_SHELL_SLOTS * 2, gru), nn.ReLU())
        self.register_buffer("pos_enc",
                             torch.arange(N_SHELL_SLOTS).float().div(N_SHELL_SLOTS).view(1, -1, 1),
                             persistent=False)

        self.fuse = nn.Sequential(nn.Linear(hidden + gru, hidden),
                                  nn.ReLU(),
                                  nn.Dropout(dropout))
        self.res = nn.ModuleList([ResBlock(hidden, dropout) for _ in range(depth)])
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.414)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, p in m.named_parameters():
                    if "weight_ih" in name:
                        nn.init.orthogonal_(p.data, gain=1.0)
                    elif "weight_hh" in name:
                        nn.init.orthogonal_(p.data, gain=1.0)
                    else:
                        nn.init.zeros_(p.data)
        nn.init.orthogonal_(self.pi.weight, gain=0.01)

    # ------------------------------------------------------------------
    def _split(self, obs: torch.Tensor):
        scalar = torch.cat([obs[:, :2], obs[:, 2 + N_SHELL_SLOTS:]], dim=-1)
        shell = obs[:, 2:2 + N_SHELL_SLOTS].unsqueeze(-1)          # (B, 7, 1)
        seq = torch.cat([shell, self.pos_enc.expand(shell.size(0), -1, -1)], dim=-1)
        return scalar, seq

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scalar, seq = self._split(obs)
        s = self.scalar(scalar)
        if self.use_gru:
            out, _ = self.shell_gru(seq)
            h_seq = out[:, -1]
        else:
            h_seq = self.shell_mlp(seq.flatten(1))
        h = self.fuse(torch.cat([s, h_seq], dim=-1))
        for blk in self.res:
            h = blk(h)
        return self.pi(h), self.v(h).squeeze(-1)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def act(self, obs: Sequence[float], mask: Sequence[bool],
            greedy: bool = False) -> Tuple[int, float, float]:
        """按动作掩码采样。返回 (动作, logπ, V(s))。"""
        if self.use_patch and mask[5] and abs(float(obs[2])) < 1e-6:
            # 已知下一发是空弹：白打自己一枪，不伤人还保留出手权。
            return 5, 0.0, 0.0
        device = next(self.parameters()).device
        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        m = torch.as_tensor(mask, dtype=torch.bool, device=device).unsqueeze(0)

        was_training = self.training
        if greedy:
            self.eval()          # 评估时关掉 dropout，保证可比
        logits, value = self.forward(x)
        logits = logits.masked_fill(~m, -1e9)
        dist = Categorical(logits=logits)
        a = logits.argmax(dim=-1) if greedy else dist.sample()
        if greedy and was_training:
            self.train()
        return int(a.item()), float(dist.log_prob(a).item()), float(value.item())

    @torch.no_grad()
    def value_of(self, obs: Sequence[float]) -> float:
        """只取价值头的输出，给搜索用。"""
        device = next(self.parameters()).device
        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        was_training = self.training
        self.eval()
        _, v = self.forward(x)
        if was_training:
            self.train()
        return float(v.item())

    # ------------------------------------------------------------------
    def save(self, path: str, meta: dict | None = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({"state_dict": self.state_dict(), "meta": meta or {}}, path)

    @staticmethod
    def load(path: str, **kwargs) -> "ActorCritic":
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        meta = ckpt.get("meta", {}) or {}
        net = ActorCritic(
            obs_dim=meta.get("obs_dim", OBS_DIM),
            n_actions=meta.get("n_actions", N_ACTIONS),
            hidden=meta.get("hidden", 96),
            gru=meta.get("gru", 32),
            depth=meta.get("depth", 2),
            dropout=meta.get("dropout", 0.1),
            use_gru=meta.get("use_gru", True),
            use_patch=meta.get("use_patch", False),
        )
        # strict=False：GRU / MLP 两条弹仓分支同时存在，未被选中的一条不参与前向，
        # 旧权重里没有这条分支的键属正常情况
        net.load_state_dict(pad_scalar(ckpt["state_dict"], SCALAR_DIM),
                            strict=False)
        net.eval()
        return net


def param_count(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    net = ActorCritic()
    x = torch.zeros(4, OBS_DIM)
    logits, v = net(x)
    print(f"obs={OBS_DIM}  actions={N_ACTIONS}  params={param_count(net):,}")
    print("logits", tuple(logits.shape), "value", tuple(v.shape))
