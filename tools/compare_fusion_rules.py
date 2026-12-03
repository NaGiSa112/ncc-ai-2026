"""融合规则对比：概率空间 vs 秩空间 vs 几何空间。

为什么值得测
------------
国赛主指标 = 宏 ROC-AUC + 宏 PR-AUC，**两者都是纯排序指标**。
也就是说，任何**保序的单调变换都不改变分数** —— 决定分数的只有"谁排在谁前面"。

我们一直用的是 `half_power = 0.5·加权均值 + 0.5·加权RMS`，这是在**概率空间**做融合：
它隐含假设"概率可加"，而后验概率在成员间不一定可比（各自校准不同）。
**秩空间融合**只依赖每个成员内部的排序，天然避开跨成员的概率尺度问题。

本脚本用 `runs/b3_probs/` 里缓存的 4 个成员逐检查概率，比较 8 种融合规则：

    1. half_power        现用（0.5·mean + 0.5·sqrt(mean_sq)）
    2. arith             加权算术平均
    3. geom              加权几何平均（log 空间平均）
    4. rms               加权 RMS（half_power 的第二项单独用）
    5. rank              加权秩平均（每个成员内部先转秩）
    6. rank_arith        秩平均后再算术平均（= 纯 rank 平均，权重生效在秩空间）
    7. logit             加权 logit 平均（odds 空间）
    8. max               加权取大（保守的"任一看高就高"）

    python tools/compare_fusion_rules.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
CACHE = os.path.join(ROOT, "runs", "b3_probs")
OUT = os.path.join(ROOT, "reports", "融合规则对比_2026-12-02.json")
COLS = [f"p{k}" for k in range(1, 11)]

# v5 的配比
W = {"tiny_s42": 0.5 / 3, "tiny_s43": 0.5 / 3, "tiny_512s42": 0.5 / 3, "b3_new": 0.5}

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap            # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load():
    ids = pd.read_csv(os.path.join(CACHE, "old_valid__studyids.csv"))["Study_id"].astype(str)
    ids2 = pd.read_csv(os.path.join(CACHE, "new_valid__studyids.csv"))["Study_id"].astype(str)
    lab = np.vstack([np.load(os.path.join(CACHE, "old_valid__labels.npy")),
                     np.load(os.path.join(CACHE, "new_valid__labels.npy"))])
    allids = pd.Index(list(ids) + list(ids2))
    P = {}
    for k in W:
        z1 = np.load(os.path.join(CACHE, f"old_valid__{k}.npz"), allow_pickle=True)
        z2 = np.load(os.path.join(CACHE, f"new_valid__{k}.npz"), allow_pickle=True)
        s = pd.Index(list(z1["study"].astype(str)) + list(z2["study"].astype(str)))
        P[k] = pd.DataFrame(np.vstack([z1["prob"], z2["prob"]]), columns=COLS, index=s)
    idx = allids
    for k in P:
        idx = idx.intersection(P[k].index)
    Y = pd.DataFrame(lab, columns=list(range(1, 11)), index=allids).loc[idx].to_numpy()
    P = {k: P[k].loc[idx].to_numpy(float) for k in P}
    return Y, P, len(idx)


def macro(Y, Pm):
    a = np.nanmean([auc(Y[:, c], Pm[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], Pm[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def to_rank(Pm):
    """按列转秩并归一化到 (0,1)（平均秩处理并列）。"""
    out = np.empty_like(Pm)
    n = Pm.shape[0]
    for c in range(Pm.shape[1]):
        order = np.argsort(Pm[:, c], kind="mergesort")
        r = np.empty(n)
        r[order] = np.arange(1, n + 1)
        out[:, c] = (r - 0.5) / n
    return out


def fuse_rule(rule, P):
    ws = sum(W.values())
    if rule == "half_power":
        acc = sum(W[k] * P[k] for k in W) / ws
        sq = sum(W[k] * P[k] ** 2 for k in W) / ws
        return 0.5 * acc + 0.5 * np.sqrt(np.maximum(sq, 0.0))
    if rule == "arith":
        return sum(W[k] * P[k] for k in W) / ws
    if rule == "geom":
        eps = 1e-9
        acc = sum(W[k] * np.log(np.clip(P[k], eps, 1.0)) for k in W) / ws
        return np.exp(acc)
    if rule == "rms":
        sq = sum(W[k] * P[k] ** 2 for k in W) / ws
        return np.sqrt(np.maximum(sq, 0.0))
    if rule in ("rank", "rank_arith"):
        R = {k: to_rank(P[k]) for k in W}
        return sum(W[k] * R[k] for k in W) / ws
    if rule == "logit":
        eps = 1e-6
        L = {k: np.log(np.clip(P[k], eps, 1 - eps) /
                       (1 - np.clip(P[k], eps, 1 - eps))) for k in W}
        z = sum(W[k] * L[k] for k in W) / ws
        return 1.0 / (1.0 + np.exp(-z))
    if rule == "max":
        acc = sum(W[k] * P[k] for k in W) / ws
        mx = np.max(np.stack([W[k] * P[k] for k in W]), axis=0) / max(W.values())
        return 0.5 * acc + 0.5 * mx
    raise ValueError(rule)


def main() -> None:
    Y, P, n = load()
    print(f"  评估集 {n} 检查（v5 配比：3 Tiny 各 {W['tiny_s42']*100:.1f}% + B3 {W['b3_new']*100:.0f}%）\n")
    rules = ["half_power", "arith", "geom", "rms", "rank", "logit", "max"]
    res = {}
    print("  %-12s %-10s %-10s %s" % ("融合规则", "宏AUC", "宏PR", "主指标"))
    print("  " + "-" * 46)
    for r in rules:
        Pm = fuse_rule(r, P)
        a, q, c = macro(Y, Pm)
        res[r] = {"auc": a, "pr": q, "main": c}
        print("  %-12s %-10.6f %-10.6f %.6f" % (r, a, q, c))
    base = res["half_power"]["main"]
    best = max(res.items(), key=lambda kv: kv[1]["main"])
    print("\n  === 相对 half_power（现用）")
    for r in rules:
        d = res[r]["main"] - base
        flag = "  ← 提升" if d > 0.0005 else ("" if abs(d) <= 0.0005 else "  变差")
        print("    %-12s Δ %+.6f%s" % (r, d, flag))
    print(f"\n  最优：{best[0]}  主指标 {best[1]['main']:.6f}  "
          f"（比 half_power {best[1]['main']-base:+.6f}）")

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
