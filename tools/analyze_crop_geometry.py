"""裁剪几何的定量代理分析（替代 R2 第 1 步的"人工看图"）。

背景
----
R2 的方案第 1 步要求："从官方训练集中取此前人工发现裁剪问题、且能辨认病灶位置的样本，
用真实增强实现分别生成 A/B 裁剪框，叠回原图，按人工标记逐次统计病灶完整/部分出框/完全出框。"

**这批样本在我们的记录里不存在** —— 全库搜索只找到配置里的 `scale_min` 字段与两份方案文档，
没有任何带人工标记的样本清单。病灶定位信息也没有（我们只有 study 级类别标签）。

⇒ 本脚本做**定量代理**，回答一个不需要病灶标注也能回答的问题：
**A/B 两臂的裁剪，各自会切掉多少图像边缘？**

这是代理指标（proxy），不是 R2 要的病灶保留率。它能判断"两臂的差异有多大"，
不能判断"被切掉的是不是病灶"。

    python tools/analyze_crop_geometry.py
"""
from __future__ import annotations

import json
import math
import os
import random
import sys

import numpy as np

ROOT = r"E:\挑战赛"
OUT = os.path.join(ROOT, "reports", "裁剪几何代理分析.json")

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def sample_crop(h, w, scale_min, ratio_lo=0.85, ratio_hi=1.18, rs=None, tries=10):
    """复刻 data.py 的裁剪逻辑（行 129-139），返回 (ch, cw) 或 None。"""
    for _ in range(tries):
        scale = rs.uniform(scale_min, 1.0)
        ratio = rs.uniform(ratio_lo, ratio_hi)
        area = h * w * scale
        ch = int(round(math.sqrt(area / ratio)))
        cw = int(round(math.sqrt(area * ratio)))
        if ch <= h and cw <= w:
            return scale, ch, cw
    return None


def analyze(scale_min, n=20000, h=512, w=512, seed=2026):
    rs = random.Random(seed)
    scales, hs, ws, lost = [], [], [], []
    fallback = 0
    for _ in range(n):
        r = sample_crop(h, w, scale_min, rs=rs)
        if r is None:
            fallback += 1
            continue
        s, ch, cw = r
        scales.append(s)
        hs.append(ch)
        ws.append(cw)
        # 以"平均每边损失的比例"衡量：1 − 线性尺度
        lost.append(1.0 - math.sqrt(ch * cw) / math.sqrt(h * w))
    scales = np.array(scales)
    hs = np.array(hs)
    ws = np.array(ws)
    lost = np.array(lost)
    return {
        "scale_min": scale_min,
        "n": int(len(scales)),
        "fallback_keep_full": int(fallback),
        "scale_mean": float(scales.mean()),
        "side_len_mean_px": float(np.sqrt(hs * ws).mean()),
        "edge_lost_frac_mean": float(lost.mean()),
        "edge_lost_frac_p95": float(np.percentile(lost, 95)),
        "crop_h_min": int(hs.min()),
        "crop_w_min": int(ws.min()),
    }


def main() -> None:
    print("  复刻 data.py 的裁剪逻辑，512×512 缓存，采样 20,000 次\n")
    A = analyze(0.75)
    B = analyze(0.90)
    keys = [("scale_mean", "面积比例均值", "%.4f"),
            ("side_len_mean_px", "边长均值 (px)", "%.1f"),
            ("edge_lost_frac_mean", "每边平均损失比例", "%.4f"),
            ("edge_lost_frac_p95", "每边损失比例 p95", "%.4f"),
            ("crop_h_min", "最小裁剪边长 (px)", "%d"),
            ("crop_w_min", "最小裁剪宽度 (px)", "%d"),
            ("fallback_keep_full", "重试10次后保留全图", "%d")]
    print("  %-22s %-14s %-14s %s" % ("指标", "A: scale_min=0.75", "B: scale_min=0.90", "差"))
    print("  " + "-" * 74)
    for k, name, fmt in keys:
        a, b = A[k], B[k]
        d = b - a
        print(("  %-22s " + fmt + " " * 6 + fmt + "     %+.4f") % (name, a, b, d))

    d_edge = A["edge_lost_frac_mean"] - B["edge_lost_frac_mean"]
    print(f"\n  === 读法")
    print(f"    A 臂平均每边损失 {A['edge_lost_frac_mean']*100:.2f}% 的边缘，B 臂 {B['edge_lost_frac_mean']*100:.2f}%")
    print(f"    ⇒ B 臂多保留 {d_edge*100:.2f} 个百分点的边缘")
    print(f"    以 512 缓存计，{d_edge*512:.1f} px；以 448 输入计，{d_edge*448:.1f} px")
    print(f"    A 臂最激进的 5% 裁剪会丢掉 {A['edge_lost_frac_p95']*100:.2f}% 的每边")
    print(f"\n  === 这是代理指标，不是 R2 要的病灶保留率")
    print(f"    我们只有 study 级类别标签，没有病灶定位 ⇒ 无法判断被切掉的是不是病灶。")
    print(f"    它能回答「两臂差多少」，不能回答「差的那部分重不重要」。")
    print(f"    ⇒ 最终仍须以 R2 第 3-4 步的集成对照 + 严格区间判据来决定去留。")
    json.dump({"A_scale075": A, "B_scale090": B,
               "note": "代理指标；无病灶定位，不能代替 R2 第1步的人工保留率统计"},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
