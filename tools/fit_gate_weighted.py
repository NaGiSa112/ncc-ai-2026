"""按**赛题表述的 support-weighted F1（类 1–9）** 重拟合 Gate。

R2 发现的问题
-------------
`score_official.f1_at` 的实现是：

    tp = ((b==1)&(y==1)).sum()   # 在全部 10 列所有元素上汇总
    fp = ...
    fn = ...
    return 2*tp/(2*tp+fp+fn)

这是 **micro-F1（10 类合并计数）**，而赛题副指标表述为 **support-weighted F1**：

    F1_c = 2·TP_c / (2·TP_c + FP_c + FN_c)     对每个类单独算
    w_c  = support_c = 该类真实阳性数
    副指标 = Σ w_c · F1_c / Σ w_c               只对类 1–9 加权（类 10 不计分）

两者会选出不同的 Gate。本脚本用后者重算，并与前者对比。

    python tools/fit_gate_weighted.py 0.15 0.50 0.20
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
CACHE = os.path.join(ROOT, "runs", "b3_probs")
OUT = os.path.join(ROOT, "reports", "Gate_支持加权重拟合.json")
COLS = [f"p{k}" for k in range(1, 11)]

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
    for k in ("tiny_s42", "tiny_s43", "tiny_512s42", "b3_new"):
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


def fuse(P, share):
    w = {k: (1 - share) / 3 for k in ("tiny_s42", "tiny_s43", "tiny_512s42")}
    w["b3_new"] = share
    ws = sum(w.values())
    acc = sum(w[k] * P[k] for k in w) / ws
    sq = sum(w[k] * P[k] ** 2 for k in w) / ws
    return 0.5 * acc + 0.5 * np.sqrt(np.maximum(sq, 0.0))


def f1_support_weighted_9(Y, Pm, gate):
    """赛题表述口径：类 1–9 逐类 F1，按各类真实阳性数加权。"""
    num = 0.0
    den = 0.0
    for c in range(9):
        y = Y[:, c]
        b = (Pm[:, c] >= gate).astype(int)
        tp = float(((b == 1) & (y == 1)).sum())
        fp = float(((b == 1) & (y == 0)).sum())
        fn = float(((b == 0) & (y == 1)).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        sup = float(y.sum())
        num += sup * f1
        den += sup
    return num / max(den, 1e-9)


def f1_micro_10(Y, Pm, gate):
    """我们旧实现的口径（10 类合并计数），用于对比。"""
    b = (Pm >= gate).astype(int)
    tp = float(((b == 1) & (Y == 1)).sum())
    fp = float(((b == 1) & (Y == 0)).sum())
    fn = float(((b == 0) & (Y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)


def main() -> None:
    shares = [float(x) for x in (sys.argv[1:] or ["0.15", "0.50", "0.20"])]
    Y, P, n = load()
    print(f"  评估集 {n} 检查 / 类 1–9 阳性数 "
          f"{[int(Y[:, c].sum()) for c in range(9)]}\n")
    res = {}
    grid = np.round(np.arange(0.05, 0.96, 0.005), 3)
    for sh in shares:
        Pm = fuse(P, sh)
        new = [f1_support_weighted_9(Y, Pm, g) for g in grid]
        old = [f1_micro_10(Y, Pm, g) for g in grid]
        bi, bj = int(np.argmax(new)), int(np.argmax(old))
        res[f"{sh:.2f}"] = {
            "gate_support_weighted": float(grid[bi]),
            "f1_support_weighted": float(new[bi]),
            "gate_micro10": float(grid[bj]),
            "f1_micro10": float(old[bj]),
        }
        print(f"  B3 占比 {sh:.0%}")
        print(f"    支持加权(类1-9): Gate {grid[bi]:.3f}  F1 {new[bi]:.6f}")
        print(f"    micro(10 类，旧): Gate {grid[bj]:.3f}  F1 {old[bj]:.6f}")
        # 在旧 Gate 处的支持加权 F1，看差异有多大
        print(f"      在旧 Gate {grid[bj]:.3f} 处的支持加权 F1 = "
              f"{f1_support_weighted_9(Y, Pm, grid[bj]):.6f}")
        print(f"      在新 Gate {grid[bi]:.3f} 处的 micro F1 = "
              f"{f1_micro_10(Y, Pm, grid[bi]):.6f}")
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
