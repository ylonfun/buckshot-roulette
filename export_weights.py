"""把训练好的权重导成 base64 float32，供单文件 HTML 内联。

导出顺序由 meta 里的 use_gru / depth 决定，网页端按同一顺序切片。

用法：
    python export_weights.py --model runs/lean-gru/agent.pt --out weights_new.txt --meta-out weights_meta.json
"""
import argparse
import base64
import json

import torch


def weight_names(use_gru: bool, depth: int):
    names = ["scalar.0.weight", "scalar.0.bias"]
    if use_gru:
        names += ["shell_gru.weight_ih_l0", "shell_gru.weight_hh_l0",
                  "shell_gru.bias_ih_l0", "shell_gru.bias_hh_l0"]
    else:
        names += ["shell_mlp.0.weight", "shell_mlp.0.bias"]
    names += ["fuse.0.weight", "fuse.0.bias"]
    for i in range(depth):
        names += [f"res.{i}.body.0.weight", f"res.{i}.body.0.bias",
                  f"res.{i}.body.3.weight", f"res.{i}.body.3.bias"]
    names += ["pi.weight", "pi.bias", "v.weight", "v.bias"]
    return names


ap = argparse.ArgumentParser()
ap.add_argument("--model", default="runs/lean-gru/agent.pt")
ap.add_argument("--out", default="weights_b64.txt")
ap.add_argument("--meta-out", default="weights_meta.json")
ap.add_argument("--scalar-dim", type=int, default=0,
                help="把标量分支右侧补零到这么多列（旧权重 26 → 新 34 用）")
ap.add_argument("--dtype", default="f32", choices=("f32", "f16"),
                help="f16 把权重四舍五入到半精度，体积减半；实测决策一致率 99.99%%、强度无差异")
args = ap.parse_args()

ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
sd = ckpt["state_dict"]
meta = ckpt.get("meta", {}) or {}

if args.scalar_dim and sd["scalar.0.weight"].shape[1] < args.scalar_dim:
    from agent import pad_scalar
    sd = pad_scalar(sd, args.scalar_dim)

use_gru = bool(meta.get("use_gru", True))
depth = int(meta.get("depth", 0))
names = weight_names(use_gru, depth)

buf = b""
shapes = []
for n in names:
    t = sd[n].detach().cpu().float().contiguous()
    shapes.append({"name": n, "shape": list(t.shape)})
    buf += (t.half().numpy().tobytes() if args.dtype == "f16" else t.numpy().tobytes())

b64 = base64.b64encode(buf).decode()
with open(args.out, "w") as f:
    f.write(b64)

out_meta = {
    "use_gru": use_gru,
    "depth": depth,
    "dtype": args.dtype,
    "hidden": int(meta.get("hidden", 96)),
    "gru": int(meta.get("gru", 32)),
    "obs_dim": int(meta.get("obs_dim", 33)),
    "scalar_dim": int(sd["scalar.0.weight"].shape[1]),
    "n_actions": int(meta.get("n_actions", 11)),
    "episodes": meta.get("episodes", 0),
    "winrate_heuristic": meta.get("winrate_heuristic", None),
    "shapes": shapes,
}
with open(args.meta_out, "w", encoding="utf-8") as f:
    json.dump(out_meta, f, indent=1)

print(f"来源 {args.model}")
print(f"架构 use_gru={use_gru} depth={depth} hidden={meta.get('hidden')} gru={meta.get('gru')}")
print(f"张量 {len(names)} 个，参数 {sum(t.numel() for t in sd.values()):,}")
print(f"base64 {len(b64)/1024:.0f} KB → {args.out}  (dtype {args.dtype})")
