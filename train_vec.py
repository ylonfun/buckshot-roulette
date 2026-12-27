"""
向量化自博弈训练 v2（A2C + GAE + 势函数塑形）
============================================
在 v1（纯蒙特卡洛回报 + 稀疏 ±1）的基础上改了两处，都是冲着"信号太稀"去的：

1. **GAE(λ=0.95) 代替蒙特卡洛回报**
   原来每步的回报就是终局 ±1 折现回来，30 步后只剩 0.74，中间几十个决策共用一个
   几乎相同的目标值，advantage 差异被抹平。GAE 用价值头的每步估值做差分，
   信噪比高得多。

2. **势函数塑形（Ng/Harada/Russell 1999 的 PBRS）**
   势 Φ(s) = (我方血量 − 对手血量) / 7。每步加 γΦ(s') − Φ(s)。
   这不是"额外奖励"，是**保持最优策略不变**的等价变换，只把稀疏信号变密。
   之前试过的常数 +0.03 塑形之所以把策略带偏，就是因为它不是势差形式。

骨架与网页完全一致（hidden=96 / depth=0 / 无 GRU / 无 dropout），训完直接导出。

用法：
    python train_vec.py --episodes 400000 --batch 256 --out runs/vec2 \
        --init runs/anchor03/agent.pt --anchor runs/anchor_key.pt --anchor-lambda 0.3
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from agent import ActorCritic
from expert import expert_opp
from archetypes import StyleBot, random_style
from game import BuckshotGame, MAX_HP, MAX_ITEMS, OBS_DIM, N_ACTIONS
from opponents import heuristic_opp

SCRIPTED = {"expert": expert_opp, "heuristic": heuristic_opp}


SHAPE = {"hp": 1.0, "item": 0.0}


def potential(g, seat):
    """势函数：血量差 + 道具存量差。两者都是状态函数，做成路差奖励不会改变最优策略，
    只是把稀疏的胜负信号摊薄到每一步。"""
    opp = 1 - seat
    phi = SHAPE["hp"] * (g.hp[seat] - g.hp[opp]) / MAX_HP
    if SHAPE["item"] > 0:
        n_me = sum(g.items[seat])
        n_op = sum(g.items[opp])
        phi += SHAPE["item"] * (n_me - n_op) / (MAX_ITEMS * 2)
    return phi


class Buffer:
    def __init__(self):
        self.obs, self.mask, self.act, self.adv, self.vt = [], [], [], [], []

    def __len__(self):
        return len(self.act)

    def add_episode(self, traj, winner, seat, gamma, lam):
        T = len(traj["act"])
        if T == 0:
            return
        r_term = 0.0 if winner in (None, -1) else (1.0 if winner == seat else -1.0)

        v = traj["v"]
        phi = traj["phi"]
        rew = [0.0] * T
        for t in range(T):
            phi_next = phi[t + 1] if t < T - 1 else 0.0     # 终局势归零
            rew[t] = gamma * phi_next - phi[t]
        rew[T - 1] += r_term

        adv = [0.0] * T
        last = 0.0
        for t in range(T - 1, -1, -1):
            v_next = v[t + 1] if t < T - 1 else 0.0
            delta = rew[t] + gamma * v_next - v[t]
            last = delta + gamma * lam * last
            adv[t] = last

        self.obs.extend(traj["obs"])
        self.mask.extend(traj["mask"])
        self.act.extend(traj["act"])
        self.adv.extend(adv)
        self.vt.extend([a + vv for a, vv in zip(adv, v)])

    def tensors(self, device):
        return (
            torch.tensor(self.obs, dtype=torch.float32, device=device),
            torch.tensor(self.mask, dtype=torch.bool, device=device),
            torch.tensor(self.act, dtype=torch.long, device=device),
            torch.tensor(self.adv, dtype=torch.float32, device=device),
            torch.tensor(self.vt, dtype=torch.float32, device=device),
        )

    def clear(self):
        for x in (self.obs, self.mask, self.act, self.adv, self.vt):
            x.clear()


def masked_forward(net, obs, mask):
    logits, v = net(obs)
    return logits.masked_fill(~mask, -1e9), v


def update(net, opt, buf, cfg, anchor):
    obs, mask, act, adv, vt = buf.tensors(cfg.device)
    if obs.shape[0] < 8:
        return {"loss": 0.0, "ent": 0.0, "v": 0.0}
    logits, v = masked_forward(net, obs, mask)
    dist = Categorical(logits=logits)
    logp = dist.log_prob(act)
    ent = dist.entropy()

    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    pi_loss = -(logp * adv).mean()
    v_loss = F.mse_loss(v, vt)
    loss = pi_loss + cfg.vf_coef * v_loss - cfg.ent_coef * ent.mean()

    if anchor is not None and cfg.anchor_lambda > 0:
        ao, am, aa = anchor
        idx = torch.randint(0, ao.shape[0], (cfg.anchor_batch,), device=ao.device)
        la, _ = net(ao[idx])
        la = la.masked_fill(~am[idx], -1e9)
        loss = loss + cfg.anchor_lambda * F.cross_entropy(la, aa[idx])

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
    opt.step()
    return {"loss": float(loss.item()), "ent": float(ent.mean().item()),
            "v": float(v_loss.item())}


@torch.no_grad()
def evaluate(net, opp_name, games, rng, device):
    opp = SCRIPTED[opp_name]
    score = 0.0
    net.eval()
    for i in range(games):
        seat = i % 2
        g = BuckshotGame(rng=rng)
        guard = 0
        while not g.done and guard < 800:
            guard += 1
            p = g.turn
            if p == seat:
                x = torch.tensor([g.observe(p)], dtype=torch.float32, device=device)
                m = torch.tensor([g.action_mask(p)], dtype=torch.bool, device=device)
                lo, _ = net(x)
                a = int(lo.masked_fill(~m, -1e9).argmax(-1).item())
            else:
                a = opp(g, p, rng)
            g.step(int(a))
        if g.winner == seat:
            score += 1.0
        elif g.winner == -1:
            score += 0.5
    net.train()
    return score / games


def blank():
    return {s: {"obs": [], "mask": [], "act": [], "v": [], "phi": []} for s in (0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--depth", type=int, default=0)
    ap.add_argument("--buffer", type=int, default=16384)
    ap.add_argument("--expert-prob", type=float, default=0.35)
    ap.add_argument("--heur-prob", type=float, default=0.15)
    ap.add_argument("--fixed-opp", type=str, default="",
                    help="固定对手权重路径：给了就把所有对局都变成'我 vs 它'，"
                         "用来量一个策略的可利用度（best response 训练）")
    ap.add_argument("--pool", type=str, default="",
                    help="历史检查点池，逗号分隔的权重路径；对抗它们的对局比例由 --pool-prob 控制")
    ap.add_argument("--pool-prob", type=float, default=0.25)
    ap.add_argument("--shape-hp", type=float, default=1.0,
                    help="血量差势函数的权重（默认 1.0，即原来那套）")
    ap.add_argument("--arch-prob", type=float, default=0.0,
                    help="对手是参数化人味儿机器人的对局比例")
    ap.add_argument("--shape-item", type=float, default=0.0,
                    help="道具存量差势函数的权重；>0 时把攒道具也算进奖励")
    ap.add_argument("--anchor", type=str, default="")
    ap.add_argument("--anchor-lambda", type=float, default=0.0)
    ap.add_argument("--anchor-batch", type=int, default=512)
    ap.add_argument("--init", type=str, default="")
    ap.add_argument("--eval-every", type=int, default=50000)
    ap.add_argument("--eval-games", type=int, default=600)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=str, default="runs/vec2")
    ap.add_argument("--device", type=str, default="cuda")
    cfg = ap.parse_args()
    SHAPE["hp"] = cfg.shape_hp
    SHAPE["item"] = cfg.shape_item

    os.makedirs(cfg.out, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    device = cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
    cfg.device = device

    net = ActorCritic(hidden=cfg.hidden, depth=cfg.depth, dropout=0.0,
                      use_gru=False).to(device)
    if cfg.init:
        ck = torch.load(cfg.init, map_location="cpu", weights_only=False)
        from agent import pad_scalar
        net.load_state_dict(pad_scalar(ck["state_dict"]), strict=False)
        print(f"从 {cfg.init} 热启动（旧观察维度自动右补零）")
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    anchor = None
    if cfg.anchor:
        ck = torch.load(cfg.anchor, map_location="cpu", weights_only=False)
        anchor = (ck["obs"].to(device), ck["mask"].to(device), ck["act"].to(device))
        print(f"锚定 {ck['obs'].shape[0]:,} 条，λ={cfg.anchor_lambda}")

    B = cfg.batch
    games = [BuckshotGame(rng=rng) for _ in range(B)]
    seats = [rng.randint(0, 1) for _ in range(B)]
    # 对手模式在 pick_mode 定义后再填（见下方）
    modes = ["fixed"] * B if cfg.fixed_opp else ["self"] * B
    trajs = [blank() for _ in range(B)]
    arch_bots = [None] * B

    buf = Buffer()
    done_eps = 0
    stats = {"loss": 0.0, "ent": 0.0, "v": 0.0}
    curve = os.path.join(cfg.out, "curve.csv")
    f = open(curve, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["episode", "loss", "entropy", "v_loss", "vs_heuristic", "vs_expert"])
    f.flush()

    def reset(i):
        games[i] = BuckshotGame(rng=rng)
        seats[i] = rng.randint(0, 1)
        trajs[i] = blank()
        if cfg.fixed_opp:
            modes[i] = "fixed"
            return
        modes[i] = pick_mode()
        arch_bots[i] = StyleBot(random_style(rng), seed=rng.randrange(1 << 30))
        trajs[i] = blank()

    # 历史检查点池：让对手分布里也有"过去几代"，避免只在当前自身镜像上循环
    pool_nets = []
    for pth in (cfg.pool.split(",") if cfg.pool else []):
        pth = pth.strip()
        if not pth:
            continue
        pn = ActorCritic.load(pth).to(device)
        pn.eval()
        pool_nets.append(pn)
        print(f"  对手池 <- {pth}")
    if pool_nets:
        print(f"对手池 {len(pool_nets)} 个，pool_prob={cfg.pool_prob}")

    def pick_mode():
        u = rng.random()
        if u < cfg.expert_prob:
            return "expert"
        u -= cfg.expert_prob
        if u < cfg.heur_prob:
            return "heuristic"
        u -= cfg.heur_prob
        if pool_nets and u < cfg.pool_prob:
            return f"pool{rng.randrange(len(pool_nets))}"
        u -= cfg.pool_prob
        if cfg.arch_prob > 0 and u < cfg.arch_prob:
            return "arch"
        return "self"

    if not cfg.fixed_opp:
        for i in range(B):
            modes[i] = pick_mode()
            arch_bots[i] = StyleBot(random_style(rng), seed=rng.randrange(1 << 30))

    fixed_net = None
    if cfg.fixed_opp:
        fixed_net = ActorCritic.load(cfg.fixed_opp).to(device)
        fixed_net.eval()
        print(f"固定对手：{cfg.fixed_opp}（best response 训练）")

    print(f"device={device}  B={B}  target={cfg.episodes} eps  buffer={cfg.buffer}  "
          f"GAE λ={cfg.lam}")
    print(f"{'局数':>8} {'eps/s':>7} {'loss':>8} {'熵':>6} {'vs启发':>8} {'vs专家':>8} {'耗时':>7}")

    t0 = time.time()
    next_eval = cfg.eval_every
    while done_eps < cfg.episodes:
        obs_b, mask_b, ids = [], [], []
        for i, g in enumerate(games):
            if g.done:
                continue
            p = g.turn
            if p != seats[i] and modes[i] != "self":
                continue
            obs_b.append(g.observe(p))
            mask_b.append(g.action_mask(p))
            ids.append(i)

        # 对手（脚本 / 固定网络 / 历史检查点池）批量走一步
        op_b, op_ids = [], []
        pool_b = {}
        for i, g in enumerate(games):
            if g.done or i in ids:
                continue
            p = g.turn
            if modes[i] == "fixed":
                op_b.append(g.observe(p))
                op_ids.append(i)
            elif modes[i] == "arch":
                g.step(int(arch_bots[i].act(g, p)))
            elif modes[i].startswith("pool"):
                k = int(modes[i][4:])
                pool_b.setdefault(k, []).append((i, g.observe(p), g.action_mask(p)))
            else:
                g.step(int(SCRIPTED[modes[i]](g, p, rng)))
        for k, items in pool_b.items():
            xx = torch.tensor([it[1] for it in items], dtype=torch.float32, device=device)
            mm = torch.tensor([it[2] for it in items], dtype=torch.bool, device=device)
            with torch.no_grad():
                lo, _ = pool_nets[k](xx)
            acts = lo.masked_fill(~mm, -1e9).argmax(-1).tolist()
            for (i, _, _), a in zip(items, acts):
                games[i].step(int(a))
        if op_ids:
            xx = torch.tensor(op_b, dtype=torch.float32, device=device)
            mm = torch.tensor([games[i].action_mask(games[i].turn) for i in op_ids],
                              dtype=torch.bool, device=device)
            with torch.no_grad():
                lo, _ = fixed_net(xx)
            oa = lo.masked_fill(~mm, -1e9).argmax(-1).tolist()
            for k, i in enumerate(op_ids):
                games[i].step(int(oa[k]))

        if ids:
            x = torch.tensor(obs_b, dtype=torch.float32, device=device)
            m = torch.tensor(mask_b, dtype=torch.bool, device=device)
            logits, v = masked_forward(net, x, m)
            dist = Categorical(logits=logits)
            acts = dist.sample().tolist()
            vs = v.tolist()
            for k, i in enumerate(ids):
                g = games[i]
                p = g.turn
                tr = trajs[i][p]
                tr["obs"].append(obs_b[k])
                tr["mask"].append(mask_b[k])
                tr["act"].append(acts[k])
                tr["v"].append(vs[k])
                tr["phi"].append(potential(g, p))
                g.step(int(acts[k]))

        for i, g in enumerate(games):
            if not g.done:
                continue
            for s in (0, 1):
                buf.add_episode(trajs[i][s], g.winner, s, cfg.gamma, cfg.lam)
            done_eps += 1
            reset(i)

        if len(buf) >= cfg.buffer:
            stats = update(net, opt, buf, cfg, anchor)
            buf.clear()

        if done_eps >= next_eval:
            wr_h = evaluate(net, "heuristic", cfg.eval_games, rng, device)
            wr_e = evaluate(net, "expert", cfg.eval_games, rng, device)
            el = time.time() - t0
            print(f"{done_eps:>8} {done_eps/el:>7.0f} {stats['loss']:>8.3f} "
                  f"{stats['ent']:>6.3f} {wr_h:>8.3f} {wr_e:>8.3f} {el:>6.0f}s", flush=True)
            w.writerow([done_eps, f"{stats['loss']:.4f}", f"{stats['ent']:.4f}",
                        f"{stats['v']:.4f}", f"{wr_h:.4f}", f"{wr_e:.4f}"])
            f.flush()
            net.save(os.path.join(cfg.out, f"ckpt_{done_eps}.pt"),
                     {"obs_dim": OBS_DIM, "n_actions": N_ACTIONS, "hidden": cfg.hidden,
                      "depth": cfg.depth, "gru": 32, "dropout": 0.0, "use_gru": False,
                      "episodes": done_eps})
            next_eval += cfg.eval_every

    meta = {"obs_dim": OBS_DIM, "n_actions": N_ACTIONS, "hidden": cfg.hidden,
            "depth": cfg.depth, "gru": 32, "dropout": 0.0, "use_gru": False,
            "episodes": cfg.episodes, "seed": cfg.seed,
            "winrate_heuristic": evaluate(net, "heuristic", 800, rng, device),
            "winrate_expert": evaluate(net, "expert", 800, rng, device)}
    net.save(os.path.join(cfg.out, "agent.pt"), meta)
    f.close()
    print("最终:", meta)


if __name__ == "__main__":
    main()
