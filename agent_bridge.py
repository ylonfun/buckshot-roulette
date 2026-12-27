"""
本地桥：让「外部智能体」座位接到任意 OpenAI 兼容模型
=====================================================

网页是纯静态单文件，不能直接带 key 调 API（key 会泄露给所有访客，
而且大部分模型服务不允许浏览器直连）。这个脚本在你自己电脑上跑一个
本地端口，页面把当前对局状态 POST 过来，它替你调模型、把动作还回去。

用法：

    python agent_bridge.py --key sk-xxxx --model doubao-seed-1-6-250615 \
        --base-url https://ark.cn-beijing.volces.com/api/v3

    python agent_bridge.py --key sk-xxxx --model gpt-4o-mini \
        --base-url https://api.openai.com/v1

    python agent_bridge.py --key sk-xxxx --model glm-4-flash \
        --base-url https://open.bigmodel.cn/api/paas/v4

然后回到网页：座位里选「外部智能体」，把「本地桥：开」点亮。

只用标准库，不用装 requests。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

RULES = """你在玩一款叫《恶魔轮盘》的回合制俄罗斯轮盘赌。规则：

- 弹仓里是若干发实弹和空弹，顺序随机，双方都不知道下一发是什么。
- 轮到你时可以选择：朝自己开枪 / 朝对手开枪 / 使用一件道具。
- 朝自己开枪：如果是空弹，不掉血，而且你继续行动；如果是实弹，自己掉 1 点血，然后换手。
- 朝对手开枪：实弹造成 1 点伤害（装了手锯是 2 点），空弹只是空响，然后换手。
- 生命值归零就出局。多人局剩最后一人获胜。
- 道具：0 手锯(下一发伤害翻倍) 1 放大镜(看当前这发) 2 香烟(+1 血) 3 啤酒(退掉一发并看清它)
  4 手铐(指定对手跳过回合) 5 手机(随机查知某一发) 6 逆变器(当前这发实空翻转)
  7 过期药(五成+2血 五成-1血) 8 肾上腺素(抢对手一件道具)

核心策略提示：确定是空弹时打自己可以保住回合；实弹概率高时打对手。
"""

PROMPT = """{rules}

当前局面（JSON）：
{state}

只输出一个 JSON 对象，不要解释、不要代码块：
{{"action": <动作编号>, "target": <对手座位号，仅多人打别人/铐人时填>, "say": "<十个字以内的想法>"}}
合法动作编号：{legal}
"""


def build_prompt(state: dict) -> str:
    return PROMPT.format(
        rules=RULES,
        state=json.dumps(state, ensure_ascii=False, indent=2),
        legal=state.get("actions"),
    )


def call_model(base_url: str, key: str, model: str, prompt: str, timeout: int = 40) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "你是一个只输出 JSON 的决策器。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "max_tokens": 200,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Authorization", "Bearer " + key)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def parse_action(text: str):
    """从模型输出里抠出 action / target，容忍代码块和多余解释。"""
    obj = None
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if obj is None:
        nums = re.findall(r"-?\d+", text)
        if not nums:
            return None, None, text[:40]
        return int(nums[0]), (int(nums[1]) if len(nums) > 1 else None), text[:40]
    a = obj.get("action")
    t = obj.get("target")
    try:
        a = int(a)
    except (TypeError, ValueError):
        return None, None, str(obj)[:40]
    try:
        t = int(t) if t is not None else None
    except (TypeError, ValueError):
        t = None
    return a, t, str(obj.get("say", ""))[:40]


class Handler(BaseHTTPRequestHandler):
    args = None

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        # 线上页面是 https，访问 http://127.0.0.1 会被当成私有网络请求，
        # Chrome 要求显式允许，否则直接拦掉。
        self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if self.path in ("/", "/index.html") and self.args.page:
            with open(self.args.page, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps({
            "ok": True, "bridge": "buckshot-roulette", "model": self.args.model,
            "hint": "页面请用 --page 参数托管，然后打开 http://127.0.0.1:%d/" % self.args.port
        }, ensure_ascii=False).encode("utf-8"))

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            state = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return self._reply({"error": "bad json"}, 400)

        try:
            if self.args.mock:
                legal = state.get("actions") or [5]
                return self._reply({"action": legal[0], "target": None, "say": "mock"})
            text = call_model(self.args.base_url, self.args.key, self.args.model, build_prompt(state))
        except Exception as exc:  # noqa: BLE001
            print(f"[!] 模型调用失败: {exc}", file=sys.stderr)
            return self._reply({"error": str(exc)}, 502)

        action, target, say = parse_action(text)
        legal = state.get("actions") or []
        if action is None or action not in legal:
            print(f"[!] 模型给了非法动作 {action!r}，合法是 {legal}", file=sys.stderr)
            return self._reply({"error": "illegal action", "raw": text[:200], "action": action}, 200)

        print(f"[gen] seat={state.get('your_seat')} action={action} target={target} say={say}", file=sys.stderr)
        return self._reply({"action": action, "target": target, "say": say})

    def _reply(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="", help="API key")
    ap.add_argument("--model", default="mock", help="模型名")
    ap.add_argument("--base-url", default="https://api.openai.com/v1", help="OpenAI 兼容端点")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--mock", action="store_true", help="不调模型，永远回合法动作里的第一个，用来验证通路")
    ap.add_argument("--page", default="", help="同时托管单文件页面：浏览器打开 http://127.0.0.1:PORT/ 即可，同源不会拦")
    a = ap.parse_args()
    if not a.mock and not a.key:
        ap.error("要么给 --key，要么加 --mock")

    Handler.args = a
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    print(f"桥已启动：http://127.0.0.1:{a.port}/act   模型：{a.model}")
    if a.page:
        print(f"页面已托管：浏览器打开 http://127.0.0.1:{a.port}/   （同源，桥一定连得上）")
    else:
        print("提示：线上 https 页面直连 127.0.0.1 可能被浏览器拦，建议加 --page 用本地托管。")
    print("Ctrl+C 退出。")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
