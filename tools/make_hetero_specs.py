"""按队友文档的三条线索构造候选（官方 valid 1,559 study 同一把尺子）。

队友实测（同口径）
------------------
    v21 单模型                  主指标 0.6097
    v21 + RepViT 异构 0.5/0.5   主指标 0.6168
    异构融合相对单模型           +0.0071，且权重 0.4–0.7 都稳
我们 Q2（3 Tiny + v21@15%）   主指标 0.6052

三条线索
--------
① **异构 > 同构**：我们 3 个成员全是 ConvNeXt-Tiny，架构完全同质。
② **v21 单独就比我们整组强**：我们的 `donor_v21` 就是那个 B3。现在只给 15% 权重。
③ **过早见顶**：我们固定 12 轮且取 `last.pt`，可能选到了过拟合的末轮
   （训练同时保存了 `best.pt`，按 fold5 选；对合并臂 fold5 在训练内，选择有偏但可实测）。

本脚本产出 6 个候选 spec 供 quick_select 打分：
    V0  v21 单独                     验证"它是不是真比我们整组强"
    V1  v21 50% + Tiny50%            异构 1:1
    V2  v21 70% + Tiny30%            偏 v21
    V3  v21 50% + 2 Tiny 50%         异构 + 双 Tiny
    V4  3 Tiny + v21@15%（= 当前 Q2）  基准
    V5  best.pt 版 3 Tiny + v21@15%   检验"末轮 vs 最优轮"

    python tools/make_hetero_specs.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = r"E:\挑战赛"
MD = os.path.join(ROOT, "国赛", "提交材料_草稿", "model")
OUT = os.path.join(ROOT, "runs", "specs_hetero")
B3 = os.path.join(MD, "donor_v21.pt")

T448_LAST = {
    "s42": os.path.join(ROOT, "runs", "guosai_448_s42", "last.pt"),
    "s43": os.path.join(ROOT, "runs", "guosai_448_s43", "last.pt"),
}
T512_LAST = {"s42m": os.path.join(ROOT, "runs", "guosai_new42", "last.pt")}
T448_BEST = {
    "s42": os.path.join(ROOT, "runs", "guosai_448_s42", "best.pt"),
    "s43": os.path.join(ROOT, "runs", "guosai_448_s43", "best.pt"),
}
T512_BEST = {"s42m": os.path.join(ROOT, "runs", "guosai_new42", "best.pt")}

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def tiny(ckpt, name, w):
    return {"name": name, "ckpt": ckpt, "img_size": 448, "cache_size": 512,
            "norm": "per_image", "tta": False, "weight": w}


def b3(w):
    return {"name": "donor_v21", "ckpt": B3, "img_size": 384, "cache_size": 512,
            "norm": "imagenet3", "tta": False, "weight": w, "kind": "donor_v21"}


PLANS = {
    "V0_v21only": [b3(1.0)],
    "V1_v21_50": [b3(0.5), tiny(T448_LAST["s42"], "tiny448_s42", 0.5)],
    "V2_v21_70": [b3(0.7), tiny(T448_LAST["s42"], "tiny448_s42", 0.3)],
    "V3_v21_50_2t": [b3(0.5), tiny(T448_LAST["s42"], "tiny448_s42", 0.25),
                     tiny(T448_LAST["s43"], "tiny448_s43", 0.25)],
    "V4_q2_last": [tiny(T448_LAST["s42"], "tiny448_s42", 0.2833),
                   tiny(T448_LAST["s43"], "tiny448_s43", 0.2833),
                   tiny(T512_LAST["s42m"], "tiny512_s42m", 0.2833), b3(0.15)],
    "V5_q2_best": [tiny(T448_BEST["s42"], "tiny448_s42_b", 0.2833),
                   tiny(T448_BEST["s43"], "tiny448_s43_b", 0.2833),
                   tiny(T512_BEST["s42m"], "tiny512_s42m_b", 0.2833), b3(0.15)],
}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for tag, members in PLANS.items():
        missing = [m["ckpt"] for m in members if not os.path.exists(m["ckpt"])]
        s = sum(m["weight"] for m in members)
        shares = " / ".join(f"{m['name'][:16]}={m['weight']/s*100:.0f}%" for m in members)
        spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16",
                "members": members}
        json.dump(spec, open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        d = os.path.join(OUT, tag)
        os.makedirs(d, exist_ok=True)
        json.dump(spec, open(os.path.join(d, "deploy.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        flag = f"  ⚠️ 缺 {missing}" if missing else ""
        print(f"  {tag:<14} 成员 {len(members)}  {shares}{flag}")


if __name__ == "__main__":
    main()
