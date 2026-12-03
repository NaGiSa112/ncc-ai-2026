"""同口径对比：10 类宏（队友脚本口径） vs 9 类宏（国赛真实口径）。

发现
----
队友 `19_v21交付/01_推理/score.py` 用 `for k in range(10)` 做宏平均，
而国赛主指标**只算类 1–9**（类 10 "无异常" 提交但不计分）。
⇒ 他们公布的 `main 0.609692` 是 10 类口径；按 9 类重算是 **0.582220**。

本脚本把我们的模型也按两种口径各算一遍，做真正的同口径比较。

    python tools/compare_10cls_vs_9cls.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(RUNS, "b3_probs")
TEAM = os.path.join(RUNS, "teammate_v21", "probs_v21_merged_valid.csv")
OUT = os.path.join(ROOT, "reports", "十类vs九类口径对比.json")
COLS = [f"p{k}" for k in range(1, 11)]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap            # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def macro(Y, P, k_range):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in k_range])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in k_range])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def main() -> None:
    ids = pd.read_csv(os.path.join(CACHE, "old_valid__studyids.csv"))["Study_id"].astype(str)
    ids2 = pd.read_csv(os.path.join(CACHE, "new_valid__studyids.csv"))["Study_id"].astype(str)
    lab = np.vstack([np.load(os.path.join(CACHE, "old_valid__labels.npy")),
                     np.load(os.path.join(CACHE, "new_valid__labels.npy"))])
    allids = pd.Index(list(ids) + list(ids2))

    probs = {}
    for k in ("tiny_s42", "tiny_s43", "tiny_512s42", "b3_new"):
        z1 = np.load(os.path.join(CACHE, f"old_valid__{k}.npz"), allow_pickle=True)
        z2 = np.load(os.path.join(CACHE, f"new_valid__{k}.npz"), allow_pickle=True)
        s = pd.Index(list(z1["study"].astype(str)) + list(z2["study"].astype(str)))
        v = np.vstack([z1["prob"], z2["prob"]])
        probs[k] = pd.DataFrame(v, columns=COLS, index=s)

    team = pd.read_csv(TEAM, dtype={"Study_id": str}).groupby("Study_id")[COLS].mean()
    probs["v21_team"] = team

    idx = allids
    for k in probs:
        idx = idx.intersection(probs[k].index)
    Y = pd.DataFrame(lab, columns=list(range(1, 11)), index=allids).loc[idx].to_numpy()
    P = {k: probs[k].loc[idx].to_numpy(float) for k in probs}

    def fuse(d, w):
        acc = sq = None
        ws = 0.0
        for k, ww in w.items():
            acc = ww * d[k] if acc is None else acc + ww * d[k]
            sq = ww * d[k] ** 2 if sq is None else sq + ww * d[k] ** 2
            ws += ww
        return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))

    r3 = 1.0 / 3
    cfgs = {
        "b3_merged（我们的 B3）": {"b3_new": 1.0},
        "v21（队友 B3）": {"v21_team": 1.0},
        "3 Tiny 平均": {"tiny_s42": r3, "tiny_s43": r3, "tiny_512s42": r3},
        "v3（3Tiny + 我们B3@50%）": {"tiny_s42": 0.5 / 3, "tiny_s43": 0.5 / 3,
                                  "tiny_512s42": 0.5 / 3, "b3_new": 0.5},
        "3Tiny + 队友B3@50%": {"tiny_s42": 0.5 / 3, "tiny_s43": 0.5 / 3,
                            "tiny_512s42": 0.5 / 3, "v21_team": 0.5},
    }

    print(f"  评估集：{len(idx)} 检查 / 1,559 应为一致\n")
    print("  %-26s %-28s %-28s" % ("配置", "10 类宏（队友口径）", "9 类宏（国赛口径）"))
    print("  %-26s %-28s %-28s" % ("", "AUC / PR  / 主指标", "AUC / PR  / 主指标"))
    print("  " + "-" * 84)
    res = {}
    for name, w in cfgs.items():
        Pm = fuse(P, w)
        a10, q10, c10 = macro(Y, Pm, range(10))
        a9, q9, c9 = macro(Y, Pm, range(9))
        res[name] = {"ten": {"auc": a10, "pr": q10, "main": c10},
                     "nine": {"auc": a9, "pr": q9, "main": c9}}
        print("  %-26s %.4f/%.4f/%.4f        %.4f/%.4f/%.4f"
              % (name, a10, q10, c10, a9, q9, c9))

    print("\n  === 关键结论")
    ours = res["b3_merged（我们的 B3）"]
    team = res["v21（队友 B3）"]
    print(f"    我们的 B3   ：10类 {ours['ten']['main']:.6f}   9类 {ours['nine']['main']:.6f}")
    print(f"    队友的 v21  ：10类 {team['ten']['main']:.6f}   9类 {team['nine']['main']:.6f}")
    d9 = ours["nine"]["main"] - team["nine"]["main"]
    print(f"    ⇒ 9 类口径差 {d9:+.6f}（{'我们更强' if d9 > 0 else '他们更强'}）")
    print(f"    他们公布的是 10 类数 0.609692 —— 与我们的 9 类数不可直接比较")

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
