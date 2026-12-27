"""本地桥：网页「外部智能体」座位把局面 POST 过来，这里落盘等人（或模型）给动作。

用法：
    python llm_bridge.py                 # 监听 127.0.0.1:8765
页面侧：座位设 ext，打开「本地桥」，地址 http://127.0.0.1:8765/act

协作协议（文件都在 arena/）：
    pending.json   {"seq":n,"state":{...}}      桥刚收到的待决局面
    pending.txt    同一局面的中文摘要，给人看
    reply.json     {"seq":n,"action":6,"target":null}   外部写入，seq 必须对上
    traj.jsonl     每步 (obs, action) 追加，用于事后训练

桥会一直阻塞等 reply，最多 240 秒；超时用第一个合法动作兜底。
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
ARENA = os.path.join(ROOT, "arena")
os.makedirs(ARENA, exist_ok=True)
PEND = os.path.join(ARENA, "pending.json")
PEND_TXT = os.path.join(ARENA, "pending.txt")
REPLY = os.path.join(ARENA, "reply.json")
TRAJ = os.path.join(ARENA, "traj.jsonl")

lock = threading.Lock()
counter = {"seq": 0, "steps": 0, "games": 0, "last_winner": None}


def render(st):
    seat = st["your_seat"]
    hp, items, names = st["hp"], st["items"], st["item_slots"]

    def pack(i):
        p = [f"{names[k]}×{v}" for k, v in enumerate(items[i]) if v]
        return " ".join(p) if p else "（空）"

    others = "；".join(f"P{j + 1} {hp[j]}血 {pack(j)}"
                      for j in range(len(hp)) if j != seat)
    known = st["current_shell_known"]
    shell = "未知" if known is None else ("空弹" if known is False else "实弹")
    cuffed_me = st["cuffed"][seat]
    cuffed_other = any(st["cuffed"][j] for j in range(len(hp)) if j != seat)
    lines = [
        f"P{seat + 1}（你）{hp[seat]}血  手牌：{pack(seat)}",
        f"对手：{others}",
        f"弹仓剩 {st['shells_remaining']} 发（实 {st['live_remaining']} / 空 "
        f"{st['blank_remaining']}），下一发【{shell}】",
        f"手锯 {'已装·下一发×2' if st['saw_armed'] else '未装'}；"
        f"手铐 {'你被铐' if cuffed_me else ('对手被铐' if cuffed_other else '无')}",
        "可选：" + " / ".join(
            f"{a}={st['action_names'].get(str(a), st['action_names'].get(a, a))}"
            for a in st["actions"]),
    ]
    return "\n".join(lines)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        body = json.dumps(counter, ensure_ascii=False).encode()
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            st = json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            st = {}
        if not st.get("actions"):
            self._send({"action": 0, "say": "bados"})
            return
        with lock:
            counter["seq"] += 1
            seq = counter["seq"]
        if os.path.exists(REPLY):
            os.remove(REPLY)
        with open(PEND, "w", encoding="utf-8") as f:
            json.dump({"seq": seq, "state": st}, f, ensure_ascii=False)
        with open(PEND_TXT, "w", encoding="utf-8") as f:
            f.write(f"#{seq}\n" + render(st) + "\n")

        deadline = time.time() + 240
        act = None
        while time.time() < deadline:
            if os.path.exists(REPLY):
                try:
                    with open(REPLY, encoding="utf-8") as f:
                        r = json.load(f)
                    if int(r.get("seq", -1)) == seq:
                        act = r
                        break
                except Exception:
                    pass
            time.sleep(0.08)
        if act is None:
            act = {"action": st["actions"][0], "target": None, "say": "超时兜底"}
        act.setdefault("target", None)
        with open(TRAJ, "a", encoding="utf-8") as f:
            f.write(json.dumps({"obs": st.get("obs"), "actions": st.get("actions"),
                                "action": act["action"], "target": act.get("target")},
                               ensure_ascii=False) + "\n")
        counter["steps"] += 1
        print(f"#{seq} 动作 {act['action']} {act.get('say', '')}", flush=True)
        self._send(act)

    def _send(self, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(200)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("桥已启动 http://127.0.0.1:8765/act", flush=True)
    srv.serve_forever()
