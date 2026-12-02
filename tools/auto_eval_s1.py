"""S1 出来后自动评估：新 B3（合并重训）能不能替掉旧 v21。

背景
----
队友实测他们的 v21 在合并数据重训后单模型 0.6097、与 RepViT 异构融合 0.6168（+0.0071）。
我们的 `donor_v21` 是**旧数据版**，单独只有 0.5807。S1 就是补这个缺口。

本脚本等 `guosai_b3_merged` 训满 12 轮后：
  1. 生成 4 个候选 spec
  2. 用 quick_select 在旧/新/合并 valid 上打分
  3. 与当前 Q2（0.605228）对比

候选
----
  X0  新 B3 单独                       看它单模型有多强
  X1  3 Tiny + 新 B3@15%               直接替掉旧 v21（= Q2 的同构替代）
  X2  3 Tiny + 新 B3@25%               异构权重更高
  X3  3 Tiny + 新B3@15% + 旧B3@5%      新旧 B3 都留一点

    python tools/auto_eval_s1.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
RUNS = os.path.join(ROOT, "runs")
SPECS = os.path.join(RUNS, "specs_s1")
LOG = os.path.join(RUNS, "auto_eval_s1.log")
B3_NEW = os.path.join(RUNS, "guosai_b3_merged", "last.pt")
B3_OLD = os.path.join(ROOT, "国赛", "提交材料_草稿", "model", "donor_v21.pt")
TINYS = [os.path.join(RUNS, "guosai_448_s42", "last.pt"),
         os.path.join(RUNS, "guosai_448_s43", "last.pt"),
         os.path.join(RUNS, "guosai_new42", "last.pt")]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(m: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tiny(c, n, w):
    return {"name": n, "ckpt": c, "img_size": 448, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def b3(c, w, name="donor_b3"):
    return {"name": name, "ckpt": c, "img_size": 384, "cache_size": 512,
            "norm": "imagenet3", "tta": False, "weight": w, "kind": "donor_v21"}


def build_specs():
    os.makedirs(SPECS, exist_ok=True)
    plans = {
        "X0_newb3_only": [b3(B3_NEW, 1.0, "b3_merged")],
        "X1_3t_newb3_15": [tiny(TINYS[0], "tiny448_s42", 0.2833),
                           tiny(TINYS[1], "tiny448_s43", 0.2833),
                           tiny(TINYS[2], "tiny512_s42m", 0.2833),
                           b3(B3_NEW, 0.15, "b3_merged")],
        "X2_3t_newb3_25": [tiny(TINYS[0], "tiny448_s42", 0.25),
                           tiny(TINYS[1], "tiny448_s43", 0.25),
                           tiny(TINYS[2], "tiny512_s42m", 0.25),
                           b3(B3_NEW, 0.25, "b3_merged")],
        "X3_3t_both_b3": [tiny(TINYS[0], "tiny448_s42", 0.27),
                          tiny(TINYS[1], "tiny448_s43", 0.27),
                          tiny(TINYS[2], "tiny512_s42m", 0.27),
                          b3(B3_NEW, 0.14, "b3_merged"),
                          b3(B3_OLD, 0.05, "donor_v21_old")],
    }
    tags = []
    for tag, members in plans.items():
        miss = [m["ckpt"] for m in members if not os.path.exists(m["ckpt"])]
        if miss:
            log(f"  跳过 {tag}：缺 {miss}")
            continue
        spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": members}
        json.dump(spec, open(os.path.join(SPECS, f"{tag}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        d = os.path.join(SPECS, tag)
        os.makedirs(d, exist_ok=True)
        json.dump(spec, open(os.path.join(d, "deploy.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        s = sum(m["weight"] for m in members)
        shares = " / ".join(f"{m['name'][:16]}={m['weight']/s*100:.0f}%" for m in members)
        log(f"  {tag:<18} {shares}")
        tags.append(tag)
    return tags


def wait_done(timeout_h: float = 6.0) -> bool:
    hist = os.path.join(RUNS, "guosai_b3_merged", "history.json")
    t0 = time.time()
    while time.time() - t0 < timeout_h * 3600:
        if os.path.exists(hist):
            try:
                h = json.load(open(hist, encoding="utf-8"))["history"]
                if len(h) >= 12:
                    log(f"S1 已训满 {len(h)} 轮")
                    return True
            except Exception:
                pass
        time.sleep(180)
    log("等待超时")
    return False


def main() -> None:
    log("=== 自动评估 S1 启动 ===")
    if not wait_done():
        return
    time.sleep(30)
    tags = build_specs()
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
    with open(os.path.join(RUNS, "auto_eval_s1_out.log"), "w", encoding="utf-8") as f:
        p = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    log(f"quick_select 结束 rc={p.returncode}")
    out = os.path.join(ROOT, "reports", "quick_select.json")
    if os.path.exists(out):
        d = json.load(open(out, encoding="utf-8"))
        log("  === 累计排序（合并 composite）")
        for k, v in sorted(d.items(), key=lambda kv: -kv[1]["merged"]["composite"]):
            log("    %-20s 旧 %.6f 新 %.6f 合并 %.6f"
                % (k, v["old_valid"]["composite"], v["new_valid"]["composite"],
                   v["merged"]["composite"]))
    log("=== 完成 ===")


if __name__ == "__main__":
    main()
