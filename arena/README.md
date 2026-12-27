# 外部智能体实时对局接口

让任意模型（或人）坐进网页牌桌，一步一步做决策。页面负责发牌、判伤、渲染，决策方只管看状态、回动作。

## 一条链路

```
网页（座位 ext） --POST /act--> 本地桥 8765 --写--> arena/pending.json / pending.txt
                                     ↑                        |
                                     └----读---- arena/reply.json（带同一个 seq）
```

- 网页每到我方回合就 `POST` 完整局面，然后**阻塞等回复**（最长 240 秒，超时用第一个合法动作兜底）。
- 桥把局面落到 `arena/`，等外部写回 `reply.json`，拿到动作后返回给页面，页面继续走。
- 每步的 `(obs, 合法动作, 实际动作)` 追加进 `arena/traj.jsonl`，可直接当模仿学习数据。

## 三步开一局

```powershell
# 1. 起桥
python llm_bridge.py

# 2. 起一个带调试端口的浏览器，打开页面
#    msedge --headless=new --remote-debugging-port=9222 --user-data-dir=_cdp_profile

# 3. 让页面坐成「ext 对 gen4」，打开本地桥
node _arena_start.mjs 424242
```

## 每步怎么决策

```powershell
# 看局面（#n 是序号，回复时必须带上）
Get-Content arena\pending.txt -Raw

# 回动作
'{"seq":42,"action":6,"target":null,"say":"已知实弹，打人"}' | Set-Content -Encoding utf8 arena\reply.json
```

`action` 用页面的动作编号：0 装锯 / 1 放大镜 / 2 香烟 / 3 啤酒 / 4 手铐 / 5 打自己 / 6 打对手 / 7 手机 / 8 逆变器 / 9 过期药 / 10 肾上腺素。`target` 只在 3 人以上对「打别人/铐人」有意义。

## 状态里有什么

| 字段 | 含义 |
|---|---|
| `hp` / `items` | 双方血量、9 种道具数量 |
| `shells_remaining` / `live_remaining` / `blank_remaining` | 弹仓剩余与公开的实/空计数 |
| `current_shell_known` | 自己看得见的下一发：`true` 实 / `false` 空 / `null` 未知 |
| `saw_armed` / `cuffed` | 手锯是否已装、谁被铐着 |
| `actions` | 当前合法动作编号 |
| `obs` | 33 维观察向量，和训练网络用的是同一套，可直接喂 BC |

**没有作弊字段**：不给真实弹仓顺序，`current_shell_known` 只包含放大镜/手机/啤酒已经公开过的信息。

## 实测

2026-12-05 让模型亲自坐了 3 局，41 步决策，全链路无异常，平均每步往返约 2 秒。动作分布：打对手 13、打自己 10、放大镜 5、手机 3、过期药 3、啤酒 2、手铐 2、逆变器 2、香烟 1。

打自己 10 次不是乱打——都是「实弹概率低于一半、且自己血够厚」的局面，和网络学到的条件判断一致。

## 能拿它做什么

1. **当老师**：攒几千步轨迹，和 `runs/anchor_key.pt` 合并做持续 BC（`train.py --anchor`），把外部模型的判断蒸馏进 20k 参数的小网络。
2. **当裁判**：同一批种子分别让网络、规则、外部模型打，配对比较。
3. **当陪练接口**：任何 HTTP 客户端都能接，包括别的模型、别的语言、甚至人手动填。
