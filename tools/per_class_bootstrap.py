"""逐类 AP/AUC 的患者级 bootstrap 区间 —— 回答"哪些类根本测不准"。

为什么这是现在最该做的事
------------------------
v5 逐类 AP：c1 0.189（59 阳性）、c3 0.190（81）、c4 0.223（121）、c2 0.304（72）。
表面上看"把 c1 从 0.19 提到 0.30 就值 +0.0062 复合分"，
但 **59 个阳性样本的 AP 估计自身就可能带 ±0.05~0.10 的噪声** ——
如果噪声比增益大，那么"提升 c1"这个方向本身就不可验证。

本脚本按患者重抽，给出每类 AP/AUC 的 95% 区间宽度，
以及"复合主指标"的区间宽度，用来判断：
  - 哪个类的提升是**可测的**
  - 1.38 分的榜差（≈本地 +0.012）是否落在测量噪声里

    python tools/per_class_bootstrap.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
CACHE = os.path.join(ROOT, "runs", "b3_probs")
OUT = os.path.join(ROOT, "reports", "逐类bootstrap区间.json")
COLS = [f"p{k}" for k in range(1, 11)]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load():
    ids = pd.read_csv(os.path.join(CACHE, "old_valid__studyids.csv"))["Study_id"].astype(str)
    ids2 = pd.read_csv(os.path.join(CACHE, "new_valid__studyids.csv"))["Study_id"].astype(str)
    lab = np.vstack([np.load(os.path.join(CACHE, "old_valid__labels.npy")),
                     np.load(os.path.join(CACHE, "new_valid__labels.npy"))])
    subj = np.concatenate([np.load(os.path.join(CACHE, "old_valid__subjects.npy"), allow_pickle=True),
                           np.load(os.path.join(CACHE, "new_valid__subjects.npy"), allow_pickle=True)])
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
    s = pd.Series(subj, index=allids).loc[idx].to_numpy()
    return Y, P, s, len(idx)


def fuse(P):
    q = 0.5 / 3
    w = {"tiny_s42": q, "tiny_s43": q, "tiny_512s42": q, "b3_new": 0.5}
    ws = sum(w.values())
    acc = sum(w[k] * P[k] for k in w) / ws
    sq = sum(w[k] * P[k] ** 2 for k in w) / ws
    return 0.5 * acc + 0.5 * np.sqrt(np.maximum(sq, 0.0))


def main() -> None:
    Y, P, subj, n = load()
    F = fuse(P)
    print(f"  评估集 {n} 检查 / {len(np.unique(subj))} 患者\n")

    rng = np.random.default_rng(20261203)
    uniq = np.unique(subj)
    pos = {p: np.where(subj == p)[0] for p in uniq}
    B = 1000
    res = {"n_study": int(n), "n_patient": int(len(uniq)), "per_class": {}}
    print("  %-4s %-6s %-8s %-24s %-24s" % ("类", "阳性", "AP", "AP 95% 区间 (宽)", "AUC 95% 区间 (宽)"))
    print("  " + "-" * 76)
    comps = []
    for c in range(9):
        aps, aucs, comp = [], [], []
        for _ in range(B):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            rows = np.concatenate([pos[p] for p in pick])
            y = Y[rows, c]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            aps.append(ap(y, F[rows, c]))
            aucs.append(auc(y, F[rows, c]))
        aps, aucs = np.array(aps), np.array(aucs)
        a_lo, a_hi = np.percentile(aps, [2.5, 97.5])
        u_lo, u_hi = np.percentile(aucs, [2.5, 97.5])
        a0 = ap(Y[:, c], F[:, c])
        u0 = auc(Y[:, c], F[:, c])
        res["per_class"][f"c{c+1}"] = {
            "pos": int(Y[:, c].sum()), "ap": float(a0), "auc": float(u0),
            "ap_ci": [float(a_lo), float(a_hi)], "ap_width": float(a_hi - a_lo),
            "auc_ci": [float(u_lo), float(u_hi)], "auc_width": float(u_hi - u_lo)}
        print("  c%-3d %-6d %-8.3f [%.3f, %.3f] (%.3f)   [%.3f, %.3f] (%.3f)"
              % (c + 1, int(Y[:, c].sum()), a0, a_lo, a_hi, a_hi - a_lo, u_lo, u_hi, u_hi - u_lo))

    # 复合主指标的区间
    for _ in range(B):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pos[p] for p in pick])
        a = np.nanmean([auc(Y[rows, c], F[rows, c]) for c in range(9)])
        q = np.nanmean([ap(Y[rows, c], F[rows, c]) for c in range(9)])
        comps.append(0.5 * a + 0.5 * q)
    comps = np.array(comps)
    lo, hi = np.percentile(comps, [2.5, 97.5])
    a0 = np.nanmean([auc(Y[:, c], F[:, c]) for c in range(9)])
    q0 = np.nanmean([ap(Y[:, c], F[:, c]) for c in range(9)])
    c0 = 0.5 * a0 + 0.5 * q0
    res["composite"] = {"value": float(c0), "ci": [float(lo), float(hi)],
                        "width": float(hi - lo), "se": float(comps.std())}
    print("\n  === 复合主指标")
    print(f"    点估计 {c0:.4f}   95% 区间 [{lo:.4f}, {hi:.4f}]   宽 {hi-lo:.4f}   SE {comps.std():.4f}")

    print("\n  === 结论")
    print(f"    榜差 1.38 平台分 ≈ 本地 0.0138（若完全迁移）")
    print(f"    复合指标的 95% 区间宽度 = {hi-lo:.4f} ⇒ 单次评估的分辨力约 ±{(hi-lo)/2:.4f}")
    if hi - lo > 0.0138:
        print(f"    ⇒ **0.0138 的差落在本评估的区间内，单次评估无法确认**")
    for c in range(9):
        d = res["per_class"][f"c{c+1}"]
        if d["ap_width"] > 0.05:
            print("    c%d：AP 区间宽 %.3f ⇒ 该类的 AP 提升 <%.3f 都测不出（阳性仅 %d）"
                  % (c + 1, d["ap_width"], d["ap_width"], d["pos"]))
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
