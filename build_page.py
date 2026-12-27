"""把导出的权重与网络元信息内联进模板，产出单文件 HTML。"""
import json
from pathlib import Path

root = Path(__file__).parent
tpl = (root / "page_template.html").read_text(encoding="utf-8")

old = (root / "weights_old.txt").read_text().strip()
new = (root / "weights_new.txt").read_text().strip()
meta = json.loads((root / "weights_meta.json").read_text(encoding="utf-8"))
# 形状表只在导出时用，页面不需要
meta.pop("shapes", None)

big = (root / "weights_big.txt").read_text().strip()
meta_big = json.loads((root / "weights_meta_big.json").read_text(encoding="utf-8"))
meta_big.pop("shapes", None)

# 规则二的对手（官方规则重训的 Gen6，192/2 192 隐层，架构与 big4 一致）
gen6 = (root / "weights_gen6.txt").read_text().strip()
meta_gen6 = json.loads((root / "weights_meta_gen6.json").read_text(encoding="utf-8"))
meta_gen6.pop("shapes", None)

assert "__W_OLD__" in tpl, "模板里没有 __W_OLD__ 占位符"
assert "__W_NEW__" in tpl, "模板里没有 __W_NEW__ 占位符"
assert "__NET_META__" in tpl, "模板里没有 __NET_META__ 占位符"
assert "__W_BIG__" in tpl, "模板里没有 __W_BIG__ 占位符"
assert "__NET_META_BIG__" in tpl, "模板里没有 __NET_META_BIG__ 占位符"
assert "__W_GEN6__" in tpl, "模板里没有 __W_GEN6__ 占位符"
assert "__NET_META_GEN6__" in tpl, "模板里没有 __NET_META_GEN6__ 占位符"

out = (tpl.replace("__W_OLD__", old)
          .replace("__W_NEW__", new)
          .replace("__W_BIG__", big)
          .replace("__W_GEN6__", gen6)
          .replace("__NET_META__", json.dumps(meta, separators=(",", ":")))
          .replace("__NET_META_BIG__", json.dumps(meta_big, separators=(",", ":")))
          .replace("__NET_META_GEN6__", json.dumps(meta_gen6, separators=(",", ":"))))

target = root / "恶魔轮盘.html"
target.write_text(out, encoding="utf-8")
print(f"生成 {target.name}  {len(out)/1024:.0f} KB")
print(f"旧代 {len(old)/1024:.0f} KB · 现役 {len(new)/1024:.0f} KB · 大网 {len(big)/1024:.0f} KB · Gen6 {len(gen6)/1024:.0f} KB")
print(f"meta {meta}")
print(f"meta_big {meta_big}")
