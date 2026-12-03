"""离线给任意 B3 占比的配置重拟合 Gate（只影响副指标 F1，不影响主指标）。

为什么需要
----------
v5 交出去后若**掉分**，最可能的元凶是「B3 占比 50% 在平台分布上不成立」——
而 q2 的 15% 是在平台上被证明过的。所以备选包 v6a = 3 Tiny + 新 B3@**15%**
（只换模型、不动已被验证的权重）。

换配比后融合概率尺度变了，Gate 必须重拟合。走正式入口太慢（约 10 分钟），
这里直接用 `runs/b3_probs/` 缓存的逐成员概率离线算。

    python tools/fit_gate_offline.py 0.15 0.50
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
CACHE = os.path.join(ROOT, "runs", "b3_probs")
OUT = os.path.join(ROOT, "reports", "Gate离线重拟合.json")
COLS = [f"p{k}" for k in range(1, 11)]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from score_official import f1_at            # noqa: E402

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


def main() -> None:
    shares = [float(x) for x in (sys.argv[1:] or ["0.15", "0.50"])]
    Y, P, n = load()
    print(f"  评估集 {n} 检查（离线口径，Gate 只影响 F1）\n")
    res = {}
    for sh in shares:
        Pm = fuse(P, sh)
        grid = np.round(np.arange(0.05, 0.96, 0.005), 3)
        f1s = [f1_at(Y, Pm, g) for g in grid]
        best_i = int(np.argmax(f1s))
        res[str(sh)] = {"gate": float(grid[best_i]), "f1": float(f1s[best_i])}
        print(f"  B3 占比 {sh:.0%}:  最优 Gate = {grid[best_i]:.3f}   F1 = {f1s[best_i]:.6f}")
        # 打印最优附近，确认是平台不是尖峰
        near = [(g, f) for g, f in zip(grid, f1s) if abs(g - grid[best_i]) <= 0.03]
        tops = sorted(near, key=lambda t: -t[1])[:5]
        print("     邻域前 5: " + "  ".join(f"{g:.3f}→{f:.5f}" for g, f in tops))
    old = {}
    if os.path.exists(OUT):
        try:
            old = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            old = {}
    old.update(res)
    json.dump(old, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
