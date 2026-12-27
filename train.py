"""
自博弈训练
==========
A2C + 参数共享自博弈。两个座位用同一套网络参数，各自只看到自己视角的观察，
所以不存在信息泄漏：对方用放大镜看到什么，我方网络永远收不到。

用法：
    python train.py --episodes 5000 --out runs/base

输出：
    runs/base/learning_curve.csv   每 N 局一行的评估记录
    runs/base/agent.pt             最终权重
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from agent import ActorCritic
from game import BuckshotGame, OBS_DIM, N_ACTIONS
from opponents import OPPONENTS


# ----------------------------------------------------------------------
# 关键状态锚定（持续 BC 正则）
# ----------------------------------------------------------------------
# 一次性行为克隆会被自博弈梯度洗掉（实测 SELF 0.9% → 0%）。这里的做法是
# 每一步都在 loss 里拉一把：只对"已知下一发弹种"这一小类状态做交叉熵，
# 而不是全局模仿（全局 BC 会把策略锁死在规则打法的水平上）。
# 参考 arXiv 2402.02868 的 BC 辅助损失、AlphaStar 的全程蒸馏。
_ANCHOR = {"obs": None, "mask": None, "act": None, "lam": 0.0, "bs": 512}


def load_anchor(path: str, lam: float, bs: int = 512) -> None:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    _ANCHOR["obs"] = ckpt["obs"]
    _ANCHOR["mask"] = ckpt["mask"]
    _ANCHOR["act"] = ckpt["act"]
    _ANCHOR["lam"] = lam
    _ANCHOR["bs"] = bs
    print(f"关键状态锚定：{ckpt['obs'].shape[0]:,} 条，λ={lam}")


# ----------------------------------------------------------------------
# 一局自博弈
# ----------------------------------------------------------------------
def play_self(net: ActorCritic, rng: random.Random,
              shape: float = 0.0, eps: float = 0.0) -> Tuple[BuckshotGame, Dict]:
    """一局自博弈。shape>0 时给"空弹打自己"发小额塑形奖励。

    塑形理由：空弹打自己是这个游戏最核心的收益动作（不伤人、保留出手权），
    但 A2C 的稀疏终局奖励让它在早期探索时几乎采不到——一旦 SELF 概率掉到 0，
    就再也发现不了它的价值（策略坍塌）。给 +0.03 只是加速发现，不改变终局 ±1 的主导。
    """
    game = BuckshotGame(rng=rng)
    traj = {0: {"obs": [], "mask": [], "act": [], "rew": []},
            1: {"obs": [], "mask": [], "act": [], "rew": []}}

    while not game.done:
        p = game.turn
        obs = game.observe(p)
        mask = game.action_mask(p)
        # ε 探索：策略一旦把 SELF 压到 0，就再也采不到"空弹打自己"的收益。
        # 默认关闭——实测 3%~5% 的均匀探索会把熵压塌，反而不如行为克隆给先验。
        if eps > 0 and rng.random() < eps:
            a = rng.choice(game.legal_actions(p))
        else:
            a, _, _ = net.act(obs, mask)      # 训练必须采样，不能 greedy
        traj[p]["obs"].append(obs)
        traj[p]["mask"].append(mask)
        traj[p]["act"].append(a)

        hp0, idx0 = game.hp[p], game.idx
        game.step(a)

        r = 0.0
        if a == 5 and game.idx == idx0 + 1 and game.hp[p] == hp0:
            # 只奖励"空弹打自己"（白赚一回合）；实弹自伤由终局 ±1 自然惩罚，
            # 再额外扣分会让网络学到"永不 SELF"的保守解。
            r = 0.03 * shape
        traj[p]["rew"].append(r)

    return game, traj


def play_mixed(net: ActorCritic, rng: random.Random,
               league_prob: float = 0.5, shape: float = 0.0) -> Tuple[BuckshotGame, Dict]:
    """一部分局让对手换成人写的规则打法，其余照旧自博弈。

    为什么需要这个：纯自博弈里双方都不会"空弹打自己"，没有选择压力淘汰这个
    缺陷，策略一旦把 SELF 压到 0 就再也不会采到（死锁）。换一个会用 SELF 的
    对手上来，这个动作就有了收益差异，梯度才会把它捡回来。

    对规则打法的局只记录我方轨迹——对方是固定策略，它的样本对
    on-policy 的 A2C 是 off-policy 的，混进去只会污染梯度。
    """
    from _me_vs_ai import my_act

    game = BuckshotGame(rng=rng)
    my_seat = rng.randint(0, 1)
    use_rule = league_prob > 0 and rng.random() < league_prob
    traj = {my_seat: {"obs": [], "mask": [], "act": [], "rew": []}}

    while not game.done:
        p = game.turn
        obs = game.observe(p)
        mask = game.action_mask(p)
        if use_rule and p != my_seat:
            a = my_act(game, p, rng)
            game.step(int(a))
            continue

        a, _, _ = net.act(obs, mask)
        traj[my_seat]["obs"].append(obs)
        traj[my_seat]["mask"].append(mask)
        traj[my_seat]["act"].append(a)

        hp0, idx0 = game.hp[p], game.idx
        game.step(a)

        r = 0.0
        if a == 5 and game.idx == idx0 + 1 and game.hp[p] == hp0:
            r = 0.03 * shape
        traj[my_seat]["rew"].append(r)

    return game, traj


def build_batch(traj: Dict, game: BuckshotGame, gamma: float, device: str):
    """把两条轨迹拼成一个 batch，用 reward-to-go 算折扣回报。

    每步有 shaping 奖励（空弹打自己 +0.03、实弹打自己 -0.03），
    终局另给 ±1：
        G_t = rew[t] + gamma*rew[t+1] + ... + gamma^(T-t) * r
    """
    obs, mask, act, ret = [], [], [], []

    for p in list(traj.keys()):          # 混合对手训练时只有我方一条轨迹
        T = len(traj[p]["act"])
        if T == 0:
            continue
        if game.winner == -1:
            r = 0.0
        else:
            r = 1.0 if game.winner == p else -1.0

        rew = traj[p].get("rew") or [0.0] * T
        G = r
        rets = [0.0] * T
        for t in range(T - 1, -1, -1):
            G = rew[t] + gamma * G
            rets[t] = G
        for t in range(T):
            obs.append(traj[p]["obs"][t])
            mask.append(traj[p]["mask"][t])
            act.append(traj[p]["act"][t])
            ret.append(rets[t])

        # 镜像轨迹（对手视角）：胜负与 shaping 都取反
        m = traj[p].get("mirror")
        if m:
            Tm = len(m["act"])
            mrew = m.get("rew") or [0.0] * Tm
            G = -r
            for t in range(Tm - 1, -1, -1):
                G = -mrew[t] + gamma * G
                obs.append(m["obs"][t])
                mask.append(m["mask"][t])
                act.append(m["act"][t])
                ret.append(G)

    return (
        torch.tensor(obs, dtype=torch.float32, device=device),
        torch.tensor(mask, dtype=torch.bool, device=device),
        torch.tensor(act, dtype=torch.long, device=device),
        torch.tensor(ret, dtype=torch.float32, device=device),
    )


def update(net, opt, traj, game, gamma, ent_coef, vf_coef, device) -> Dict[str, float]:
    obs, mask, act, ret = build_batch(traj, game, gamma, device)
    if obs.dim() < 2 or obs.shape[0] < 2:
        # 极端局面（我方一步未走 / 整局只有一个样本）无法归一化 advantage，跳过这次更新
        return {"loss": 0.0, "pi_loss": 0.0, "v_loss": 0.0, "entropy": 0.0}

    logits, v = net(obs)
    logits = logits.masked_fill(~mask, -1e9)
    dist = Categorical(logits=logits)
    logp = dist.log_prob(act)
    ent = dist.entropy()

    adv = ret - v.detach()
    if adv.numel() > 1:
        # 单步回合时 std 的自由度为 0，会算出 NaN
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

    pi_loss = -(logp * adv).mean()
    v_loss = F.mse_loss(v, ret)
    loss = pi_loss + vf_coef * v_loss - ent_coef * ent.mean()

    anchor_loss = torch.zeros(())
    if _ANCHOR["lam"] > 0 and _ANCHOR["obs"] is not None:
        n = _ANCHOR["obs"].shape[0]
        idx = torch.randint(0, n, (_ANCHOR["bs"],))
        ao = _ANCHOR["obs"][idx]
        am = _ANCHOR["mask"][idx]
        aa = _ANCHOR["act"][idx]
        logits_a, _ = net(ao)
        logits_a = logits_a.masked_fill(~am, -1e9)
        anchor_loss = F.cross_entropy(logits_a, aa)
        loss = loss + _ANCHOR["lam"] * anchor_loss

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
    opt.step()

    return {
        "loss": float(loss.item()),
        "pi_loss": float(pi_loss.item()),
        "v_loss": float(v_loss.item()),
        "entropy": float(ent.mean().item()),
    }


# ----------------------------------------------------------------------
# 评估
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate(net, opp_name: str, n_games: int, rng: random.Random,
             device: str) -> float:
    opp = OPPONENTS[opp_name]
    score = 0.0
    for i in range(n_games):
        seat = i % 2                      # 交替先手，消除座位偏差
        game = BuckshotGame(rng=rng)
        while not game.done:
            p = game.turn
            if p == seat:
                a, _, _ = net.act(game.observe(p), game.action_mask(p), greedy=True)
            else:
                a = opp(game, p, rng)
            game.step(a)
        if game.winner == seat:
            score += 1.0
        elif game.winner == -1:
            score += 0.5
    return score / n_games


# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--ent-coef", type=float, default=0.01)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="L2 正则（Adam 的 weight_decay），0 表示不加")
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--gru", type=int, default=32)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--no-gru", action="store_true",
                    help="关闭弹仓 GRU，用同容量 MLP 读序列（消融用）")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-games", type=int, default=200)
    ap.add_argument("--shape", type=float, default=0.0,
                    help="空弹打自己的塑形奖励倍率，0 表示关闭（默认关）")
    ap.add_argument("--eps-explore", type=float, default=0.0,
                    help="均匀随机探索比例，0 表示关闭（默认关）")
    ap.add_argument("--init", type=str, default="",
                    help="从已有权重初始化（行为克隆产物），空表示随机初始化")
    ap.add_argument("--league-prob", type=float, default=0.0,
                    help="每局把对手换成人写规则打法的概率（混合对手训练，"
                         "用来把'空弹打自己'这个动作重新放回策略里）")
    ap.add_argument("--anchor", type=str, default="",
                    help="关键状态示范数据（make_anchor.py 生成），配合 --anchor-lambda "
                         "做持续行为克隆正则")
    ap.add_argument("--anchor-lambda", type=float, default=0.1,
                    help="关键状态交叉熵项的权重")
    ap.add_argument("--anchor-batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/base")
    ap.add_argument("--save-every", type=int, default=2000,
                    help="每隔多少局存一次 checkpoint，0 表示只在最后存")
    ap.add_argument("--device", type=str, default="cpu")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"

    net = ActorCritic(hidden=args.hidden, gru=args.gru, depth=args.depth,
                      dropout=args.dropout, use_gru=not args.no_gru).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)

    if args.init:
        # 行为克隆权重：结构必须与本次配置一致，否则 strict=False 会静默半加载
        ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
        net.load_state_dict(ckpt["state_dict"], strict=False)
        print(f"从 {args.init} 初始化（BC 预训练）")

    if args.anchor:
        load_anchor(args.anchor, args.anchor_lambda, args.anchor_batch)

    n_params = sum(p.numel() for p in net.parameters())
    print(f"device={device}  参数量={n_params:,}  局数={args.episodes}")
    print(f"{'局数':>6} {'loss':>8} {'熵':>6} {'vs随机':>8} {'vs启发式':>9} {'耗时':>7}")

    curve_path = os.path.join(args.out, "learning_curve.csv")
    with open(curve_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "loss", "pi_loss", "v_loss", "entropy",
                    "winrate_random", "winrate_heuristic"])

        # 训练前基线
        wr_r = evaluate(net, "random", args.eval_games, rng, device)
        wr_h = evaluate(net, "heuristic", args.eval_games, rng, device)
        w.writerow([0, "", "", "", "", f"{wr_r:.4f}", f"{wr_h:.4f}"])
        print(f"{0:>6} {'-':>8} {'-':>6} {wr_r:>8.3f} {wr_h:>9.3f}")
        f.flush()

        t0 = time.time()
        stats = {"loss": 0.0}
        for ep in range(1, args.episodes + 1):
            if args.league_prob > 0:
                game, traj = play_mixed(net, rng, league_prob=args.league_prob,
                                        shape=args.shape)
            else:
                game, traj = play_self(net, rng, shape=args.shape, eps=args.eps_explore)
            stats = update(net, opt, traj, game, args.gamma,
                           args.ent_coef, args.vf_coef, device)

            if ep % args.eval_every == 0:
                wr_r = evaluate(net, "random", args.eval_games, rng, device)
                wr_h = evaluate(net, "heuristic", args.eval_games, rng, device)
                w.writerow([ep, f"{stats['loss']:.4f}", f"{stats['pi_loss']:.4f}",
                            f"{stats['v_loss']:.4f}", f"{stats['entropy']:.4f}",
                            f"{wr_r:.4f}", f"{wr_h:.4f}"])
                f.flush()
                el = time.time() - t0
                print(f"{ep:>6} {stats['loss']:>8.4f} {stats['entropy']:>6.3f} "
                      f"{wr_r:>8.3f} {wr_h:>9.3f} {el:>6.1f}s", flush=True)

            if args.save_every and ep % args.save_every == 0:
                net.save(os.path.join(args.out, f"ckpt_{ep}.pt"),
                         {"obs_dim": OBS_DIM, "n_actions": N_ACTIONS,
                          "hidden": args.hidden, "gru": args.gru,
                          "depth": args.depth, "dropout": args.dropout,
                          "use_gru": not args.no_gru,
                          "episodes": ep})

    # 最终模型 + 小规模复评（更多局数，降低方差）
    final_r = evaluate(net, "random", 1000, rng, device)
    final_h = evaluate(net, "heuristic", 1000, rng, device)
    meta = {
        "obs_dim": OBS_DIM, "n_actions": N_ACTIONS,
        "hidden": args.hidden, "gru": args.gru,
        "depth": args.depth, "dropout": args.dropout,
        "use_gru": not args.no_gru,
        "episodes": args.episodes, "seed": args.seed,
        "winrate_random": final_r, "winrate_heuristic": final_h,
    }
    model_path = os.path.join(args.out, "agent.pt")
    net.save(model_path, meta)

    print(f"\n最终（各 1000 局，交替座位）")
    print(f"  vs 随机   {final_r:.3f}")
    print(f"  vs 启发式 {final_h:.3f}")
    print(f"  模型 → {model_path}")
    print(f"  曲线 → {curve_path}")


if __name__ == "__main__":
    main()
