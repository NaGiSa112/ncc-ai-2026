"""把网格模型写成 quick_select 的 spec，并逐个评估。

评估口径（关键）
---------------
v5 的平台结果给了迁移率 **34.8%**（本地涨 0.72 点 → 平台涨 0.25 点）。
⇒ 要产生 ≥0.1 分的平台提升，本地需要 **≥0.003**；要产生 0.35 分，需要 **≥0.010**。
因此本轮的筛选门槛设为 **+0.003（值得占一格）**，优先级线 **+0.010**。

接入方式
--------
统一用 REPLACE（替掉一只 Tiny，成员数不变、延迟不变），
唯一的例外是 B3 平均：把 50% 的权重拆给两只 B3（各 25%）。

    python tools/build_grid_specs.py            # 只生成 spec
    python tools/build_grid_specs.py --run      # 生成并评估
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
SPECS = os.path.join(RUNS, "specs_grid")
PY = sys.executable

TINY = {"t42": os.path.join(RUNS, "guosai_448_s42", "last.pt"),
        "t43": os.path.join(RUNS, "guosai_448_s43", "last.pt"),
        "t512": os.path.join(RUNS, "guosai_new42", "last.pt")}
B3 = os.path.join(RUNS, "guosai_b3_merged", "last.pt")
CAND = {
    "A1": (os.path.join(RUNS, "grid_A1", "last.pt"), "cnx_small448", 448),
    "A2": (os.path.join(RUNS, "guosai_grid_A2", "last.pt"), "cnx_base448", 448),
    "A3": (os.path.join(RUNS, "grid_A3", "last.pt"), "vitb_dino336", 336),
    "A4": (os.path.join(RUNS, "grid_A4", "last.pt"), "vits_dino336", 336),
    "B1": (os.path.join(RUNS, "grid_B1", "last.pt"), "tiny448_ema", 448),
    "B2": (os.path.join(RUNS, "guosai_grid_B2", "last.pt"), "tiny448_e16", 448),
    "B3": (os.path.join(RUNS, "guosai_grid_B3", "last.pt"), "tiny448_dp25", 448),
    "B4": (os.path.join(RUNS, "guosai_grid_B4", "last.pt"), "tiny448_ema16", 448),
    "C1": (os.path.join(RUNS, "guosai_grid_C1", "last.pt"), "b3_s43", 384),
    "C2": (os.path.join(RUNS, "guosai_grid_C2", "last.pt"), "b3_ema", 384),
}

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def m(ck, name, size, w):
    return {"name": name, "ckpt": ck, "img_size": size, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def write(tag, members):
    os.makedirs(SPECS, exist_ok=True)
    miss = [x["ckpt"] for x in members if not os.path.exists(x["ckpt"])]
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
    return tag


def main() -> None:
    q = 0.5 / 3          # 三只 Tiny 各占 1/6
    tags = []

    # 基准：v5
    t = write("GBASE_v5", [m(TINY["t42"], "tiny448_s42", 448, q),
                           m(TINY["t43"], "tiny448_s43", 448, q),
                           m(TINY["t512"], "tiny512_s42m", 448, q),
                           m(B3, "b3_merged", 384, 0.5)])
    if t:
        tags.append(t)

    # A 组：换骨干
    for k in ("A2", "A1"):
        ck, nm, sz = CAND[k]
        t = write(f"G{k}_REPLACE", [m(TINY["t42"], "tiny448_s42", 448, q),
                                    m(TINY["t43"], "tiny448_s43", 448, q),
                                    m(ck, nm, sz, q),
                                    m(B3, "b3_merged", 384, 0.5)])
        if t:
            tags.append(t)

    # B 组：同架构换配方（替掉 t512 那格，保持 448）
    for k in ("B1", "B2", "B4"):
        ck, nm, sz = CAND[k]
        t = write(f"G{k}_REPLACE", [m(TINY["t42"], "tiny448_s42", 448, q),
                                    m(TINY["t43"], "tiny448_s43", 448, q),
                                    m(ck, nm, sz, q),
                                    m(B3, "b3_merged", 384, 0.5)])
        if t:
            tags.append(t)

    # C 组：B3 双 seed 平均（50% 拆成 25% + 25%）
    t = write("GC1_B3avg", [m(TINY["t42"], "tiny448_s42", 448, q),
                            m(TINY["t43"], "tiny448_s43", 448, q),
                            m(TINY["t512"], "tiny512_s42m", 448, q),
                            m(B3, "b3_merged", 384, 0.25),
                            m(CAND["C1"][0], "b3_s43", 384, 0.25)])
    if t:
        tags.append(t)
    # C2：用 EMA 版 B3 替掉 b3_merged
    t = write("GC2_REPLACE", [m(TINY["t42"], "tiny448_s42", 448, q),
                              m(TINY["t43"], "tiny448_s43", 448, q),
                              m(TINY["t512"], "tiny512_s42m", 448, q),
                              m(CAND["C2"][0], "b3_ema", 384, 0.5)])
    if t:
        tags.append(t)

    print(f"  生成 {len(tags)} 个 spec: {tags}")
    if "--run" not in sys.argv:
        return

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, ".pylibs"),
                                         os.path.join(ROOT, "src"),
                                         os.path.join(ROOT, "tools")])
    env["PYTHONIOENCODING"] = "utf-8"
    env["CXR_ROOT_DIR"] = ROOT
    cmd = [PY, "-u", os.path.join(ROOT, "tools", "quick_select.py")] + tags
    print("  开始评估…")
    p = subprocess.run(cmd, env=env)
    print(f"  quick_select rc={p.returncode}")


if __name__ == "__main__":
    main()
