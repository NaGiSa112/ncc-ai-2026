"""评估 in12k 起点的成效 + 去掉旧 v21 的对照。

背景
----
R1 = `guosai_448i12k_s42`：与 `guosai_448_s42` 同 seed、同数据、同配方，
**唯一差别是预训练起点**（in1k → in12k_ft_in1k）。这一条能干净地回答"换起点值不值"。

同时补两个对照：
    V6  3 Tiny（去掉旧 v21，各 1/3）
    V7  2 Tiny（去掉旧 v21，各 1/2）
因为实测旧 v21 单模型只有 0.5807，而 Q2 里给了它 15%。

    python tools/make_in12k_specs.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = r"E:\挑战赛"
MD = os.path.join(ROOT, "国赛", "提交材料_草稿", "model")
OUT = os.path.join(ROOT, "runs", "specs_hetero")
B3 = os.path.join(MD, "donor_v21.pt")

NEW12K = os.path.join(ROOT, "runs", "guosai_448i12k_s42", "last.pt")
NEW12K_B = os.path.join(ROOT, "runs", "guosai_448i12k_s42", "best.pt")
OLD_S42 = os.path.join(ROOT, "runs", "guosai_448_s42", "last.pt")
OLD_S43 = os.path.join(ROOT, "runs", "guosai_448_s43", "last.pt")
OLD_512 = os.path.join(ROOT, "runs", "guosai_new42", "last.pt")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def tiny(c, n, w):
    return {"name": n, "ckpt": c, "img_size": 448, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def b3(w):
    return {"name": "donor_v21", "ckpt": B3, "img_size": 384, "cache_size": 512,
            "norm": "imagenet3", "tta": False, "weight": w, "kind": "donor_v21"}


PLANS = {
    # 单模型对照：in12k vs in1k（同 seed，唯一变量）
    "W1_i12k_only": [tiny(NEW12K, "tiny448i12k_s42", 1.0)],
    "W2_in1k_only": [tiny(OLD_S42, "tiny448_s42", 1.0)],
    # 换入集成
    "W3_i12k_3t": [tiny(NEW12K, "tiny448i12k_s42", 0.3333),
                   tiny(OLD_S43, "tiny448_s43", 0.3333),
                   tiny(OLD_512, "tiny512_s42m", 0.3333)],
    "W4_i12k_3t_b3": [tiny(NEW12K, "tiny448i12k_s42", 0.2833),
                      tiny(OLD_S43, "tiny448_s43", 0.2833),
                      tiny(OLD_512, "tiny512_s42m", 0.2833), b3(0.15)],
    # 去掉旧 v21 的对照
    "V6_3t_only": [tiny(OLD_S42, "tiny448_s42", 0.3333),
                   tiny(OLD_S43, "tiny448_s43", 0.3333),
                   tiny(OLD_512, "tiny512_s42m", 0.3333)],
    "V7_2t_only": [tiny(OLD_S42, "tiny448_s42", 0.5),
                   tiny(OLD_S43, "tiny448_s43", 0.5)],
}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for tag, members in PLANS.items():
        miss = [m["ckpt"] for m in members if not os.path.exists(m["ckpt"])]
        s = sum(m["weight"] for m in members)
        shares = " / ".join(f"{m['name'][:18]}={m['weight']/s*100:.0f}%" for m in members)
        spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": members}
        json.dump(spec, open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        d = os.path.join(OUT, tag)
        os.makedirs(d, exist_ok=True)
        json.dump(spec, open(os.path.join(d, "deploy.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  {tag:<14} 成员 {len(members)}  {shares}" + (f"  ⚠️ 缺 {miss}" if miss else ""))


if __name__ == "__main__":
    main()
