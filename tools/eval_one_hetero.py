"""按模型逐个评估异构骨干（H2/H3），训完一个评一个。

与 `auto_eval_hetero.py` 的区别
------------------------------
那个版本等三个模型全训完才一起评（7 个配置 × 10 分钟 = 70 分钟，且都要堆到最后）。
本脚本按给定模型评估，每次只跑 3 个配置（BASE_v3 + REPLACE + ADD），约 30 分钟。

用法
----
    python tools/eval_one_hetero.py H2_mobilevitv2
    python tools/eval_one_hetero.py H3_dinov3
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
SPECS = os.path.join(RUNS, "specs_hetero2")
PY = sys.executable

T = {"t42": os.path.join(RUNS, "guosai_448_s42", "last.pt"),
     "t43": os.path.join(RUNS, "guosai_448_s43", "last.pt"),
     "t512": os.path.join(RUNS, "guosai_new42", "last.pt")}
B3 = os.path.join(RUNS, "guosai_b3_merged", "last.pt")
HETERO = {
    "H1_repvit": (os.path.join(RUNS, "guosai_repvit_m09", "last.pt"), "repvit_m09"),
    "H2_mobilevitv2": (os.path.join(RUNS, "guosai_mobilevitv2_100", "last.pt"), "mvitv2_100"),
    "H3_dinov3": (os.path.join(RUNS, "guosai_dinov3_tiny", "last.pt"), "dinov3_tiny"),
}

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def tiny(k, n, w):
    return {"name": n, "ckpt": T[k], "img_size": 448, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def het(c, n, w):
    return {"name": n, "ckpt": c, "img_size": 448, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def b3(w):
    return {"name": "b3_merged", "ckpt": B3, "img_size": 384, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def write(tag, members):
    os.makedirs(SPECS, exist_ok=True)
    miss = [m["ckpt"] for m in members if not os.path.exists(m["ckpt"])]
    if miss:
        print(f"  跳过 {tag}: 缺 {miss}")
        return None
    s = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": members}
    json.dump(s, open(os.path.join(SPECS, f"{tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    d = os.path.join(SPECS, tag)
    os.makedirs(d, exist_ok=True)
    json.dump(s, open(os.path.join(d, "deploy.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tot = sum(m["weight"] for m in members)
    print("  %-24s %s" % (tag, " / ".join(f"{m['name'][:12]}={m['weight']/tot*100:.0f}%"
                                          for m in members)))
    return tag


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("用法: eval_one_hetero.py <H1_repvit|H2_mobilevitv2|H3_dinov3>")
    key = sys.argv[1]
    if key not in HETERO:
        raise SystemExit(f"未知模型 {key}")
    ck, hn = HETERO[key]
    if not os.path.exists(ck):
        raise SystemExit(f"权重不存在（还没训完？）: {ck}")

    q = 0.5 / 3
    tags = []
    t = write("BASE_v3", [tiny("t42", "tiny448_s42", q), tiny("t43", "tiny448_s43", q),
                          tiny("t512", "tiny512_s42m", q), b3(0.5)])
    if t:
        tags.append(t)
    t = write(f"{key}_REPLACE", [tiny("t42", "tiny448_s42", q), tiny("t43", "tiny448_s43", q),
                                 het(ck, hn, q), b3(0.5)])
    if t:
        tags.append(t)
    t = write(f"{key}_ADD", [tiny("t42", "tiny448_s42", q * 0.8),
                             tiny("t43", "tiny448_s43", q * 0.8),
                             tiny("t512", "tiny512_s42m", q * 0.8),
                             het(ck, hn, 0.10), b3(0.40)])
    if t:
        tags.append(t)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, ".pylibs"),
                                         os.path.join(ROOT, "src"),
                                         os.path.join(ROOT, "tools")])
    env["PYTHONIOENCODING"] = "utf-8"
    env["CXR_ROOT_DIR"] = ROOT
    cmd = [PY, "-u", os.path.join(ROOT, "tools", "quick_select.py")] + tags
    p = subprocess.run(cmd, env=env)
    print(f"\n  quick_select rc={p.returncode}")
    out = os.path.join(ROOT, "reports", "quick_select.json")
    if os.path.exists(out):
        d = json.load(open(out, encoding="utf-8"))
        base = d.get("BASE_v3", {}).get("merged", {}).get("composite")
        print("\n  === 本模型结果")
        for k in tags:
            if k in d:
                v = d[k]["merged"]["composite"]
                delta = (v - base) if base is not None else 0
                flag = "✅ 有增益" if k != "BASE_v3" and delta > 0.0003 else (
                    "≈ 持平" if abs(delta) <= 0.0003 else ("—" if k == "BASE_v3" else "❌ 变差"))
                print(f"    {k:<26} 合并 {v:.6f}  Δ {delta:+.6f}  {flag}")


if __name__ == "__main__":
    main()
