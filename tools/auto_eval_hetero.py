"""异构骨干的自动评估：每训完一个就立刻按"替换一只 Tiny"的口径评估。

评估口径（关键：不增加延迟）
--------------------------
v3 现在是 3×Tiny(各 16.7%) + B3_merged(50%)，T4 实测 75.5 ms。
新成员有两种接入方式：

    R 替换  把一只 Tiny 换成异构骨干（成员数不变、延迟基本不变）
    A 追加  再加一个成员（延迟 + 约 8~12 ms，需实测确认仍 ≤ 90 ms）

本脚本同时评估两种，并给出对应延迟的粗估。

    python tools/auto_eval_hetero.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
SPECS = os.path.join(RUNS, "specs_hetero2")
LOG = os.path.join(RUNS, "auto_eval_hetero.log")
PY = sys.executable

TINYS = {
    "t42": (os.path.join(RUNS, "guosai_448_s42", "last.pt"), "tiny448_s42"),
    "t43": (os.path.join(RUNS, "guosai_448_s43", "last.pt"), "tiny448_s43"),
    "t512": (os.path.join(RUNS, "guosai_new42", "last.pt"), "tiny512_s42m"),
}
B3 = (os.path.join(RUNS, "guosai_b3_merged", "last.pt"), "b3_merged")
HETERO = [
    ("H1_repvit", os.path.join(RUNS, "guosai_repvit_m09", "last.pt"), "repvit_m09"),
    ("H2_mobilevitv2", os.path.join(RUNS, "guosai_mobilevitv2_100", "last.pt"), "mvitv2_100"),
    ("H3_dinov3", os.path.join(RUNS, "guosai_dinov3_tiny", "last.pt"), "dinov3_tiny"),
]
B3_SHARE = 0.50

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(m: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tiny(ck, n, w):
    return {"name": n, "ckpt": ck, "img_size": 448, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def het(ck, n, w):
    return {"name": n, "ckpt": ck, "img_size": 448, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def b3(w):
    return {"name": "b3_merged", "ckpt": B3[0], "img_size": 384, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def write(tag, members):
    os.makedirs(SPECS, exist_ok=True)
    miss = [m["ckpt"] for m in members if not os.path.exists(m["ckpt"])]
    if miss:
        log(f"  跳过 {tag}: 缺 {miss}")
        return None
    s = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": members}
    json.dump(s, open(os.path.join(SPECS, f"{tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    d = os.path.join(SPECS, tag)
    os.makedirs(d, exist_ok=True)
    json.dump(s, open(os.path.join(d, "deploy.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    tot = sum(m["weight"] for m in members)
    shr = " / ".join(f"{m['name'][:14]}={m['weight']/tot*100:.0f}%" for m in members)
    log(f"  {tag:<26} {shr}")
    return tag


def build_all():
    tags = []
    rest = 1.0 - B3_SHARE
    # 基准：v3
    t = write("BASE_v3", [tiny(*TINYS["t42"], rest / 3), tiny(*TINYS["t43"], rest / 3),
                          tiny(*TINYS["t512"], rest / 3), b3(B3_SHARE)])
    if t:
        tags.append(t)
    for key, ck, hn in HETERO:
        if not os.path.exists(ck):
            continue
        # R 替换：用异构骨干替掉 t512（最小损失那格）
        t = write(f"{key}_REPLACE", [tiny(*TINYS["t42"], rest / 3),
                                     tiny(*TINYS["t43"], rest / 3),
                                     het(ck, hn, rest / 3), b3(B3_SHARE)])
        if t:
            tags.append(t)
        # A 追加：3 Tiny 各降到 (1-share)/4，异构骨干 + B3 各占一份
        q = 1.0 / 4
        t = write(f"{key}_ADD", [tiny(*TINYS["t42"], q * (1 - B3_SHARE) * 4 / 3 * 0.75),
                                 tiny(*TINYS["t43"], q * (1 - B3_SHARE) * 4 / 3 * 0.75),
                                 tiny(*TINYS["t512"], q * (1 - B3_SHARE) * 4 / 3 * 0.75),
                                 het(ck, hn, 0.15), b3(B3_SHARE - 0.15)])
        if t:
            tags.append(t)
    return tags


def main() -> None:
    log("=== 异构骨干自动评估启动 ===")
    # 等所有能训完的模型
    deadline = time.time() + 5 * 3600
    while time.time() < deadline:
        ready = sum(1 for _, ck, _ in HETERO if os.path.exists(ck))
        if ready >= 3:
            log("三个异构模型都已生成")
            break
        log(f"等待训练… 已有 {ready}/3 个权重")
        time.sleep(300)

    tags = build_all()
    if not tags:
        log("没有可评估的候选")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, ".pylibs"),
                                         os.path.join(ROOT, "src"),
                                         os.path.join(ROOT, "tools")])
    env["PYTHONIOENCODING"] = "utf-8"
    env["CXR_ROOT_DIR"] = ROOT
    cmd = [PY, "-u", os.path.join(ROOT, "tools", "quick_select.py")] + tags
    with open(os.path.join(RUNS, "auto_eval_hetero_out.log"), "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    log(f"quick_select 结束 rc={p.returncode}")
    out = os.path.join(ROOT, "reports", "quick_select.json")
    if os.path.exists(out):
        d = json.load(open(out, encoding="utf-8"))
        log("  === 本轮新增配置（按合并 composite）")
        for k, v in sorted(d.items(), key=lambda kv: -kv[1]["merged"]["composite"]):
            if any(k.startswith(t.split("_")[0]) for t in tags) or k in tags:
                log("    %-26s 旧 %.6f 新 %.6f 合并 %.6f"
                    % (k, v["old_valid"]["composite"], v["new_valid"]["composite"],
                       v["merged"]["composite"]))
    log("=== 完成 ===")


if __name__ == "__main__":
    main()
