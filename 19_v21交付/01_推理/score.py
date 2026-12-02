"""决赛新评分标准：主指标 = 0.5 x 宏平均 ROC-AUC + 0.5 x 宏平均 PR-AUC
副指标 = 单一全局阈值 Gate 下的按类真实阳性数加权 F1（数学上等于 micro-F1）

用法：
  python score.py --probs probs.csv [--labels data/valid.csv] [--level study|image]

probs.csv 需要列：Study_id, p1..p10（可含 Dicom_id / Subject_id / Predict_class）。
标签优先级：probs.csv 自带 Predict_class > --labels 指定的 csv（按 Dicom_id 对齐）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def parse_labels(s: pd.Series) -> np.ndarray:
    """与项目口径一致：';' 分隔，'10' 是"无异常"（末位，与 1-9 互斥）。"""
    y = np.zeros((len(s), 10), np.float32)
    for i, v in enumerate(s.astype(str)):
        v = v.strip()
        if v == "" or v.lower() == "nan":
            continue
        for part in v.split(";"):
            part = part.strip()
            if not part:
                continue
            k = int(part) - 1
            if 0 <= k < 10:
                y[i, k] = 1.0
    return y


def micro_f1(y: np.ndarray, p: np.ndarray, thr: float) -> tuple[float, float]:
    """返回 (micro_f1, 与"按真实阳性数加权平均各类 F1"的差) —— 用于验证两者等价。"""
    pred = (p >= thr).astype(np.int8)
    yt = y.astype(np.int8)
    tp = int(((pred == 1) & (yt == 1)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    f1_micro = 2 * tp / max(2 * tp + fp + fn, 1)

    # 加权平均各类 F1（权重 = 该类真实阳性数）
    num, den = 0.0, 0
    for k in range(10):
        tp_k = int(((pred[:, k] == 1) & (yt[:, k] == 1)).sum())
        fp_k = int(((pred[:, k] == 1) & (yt[:, k] == 0)).sum())
        fn_k = int(((pred[:, k] == 0) & (yt[:, k] == 1)).sum())
        n_k = int(yt[:, k].sum())
        if n_k == 0:
            continue
        f1_k = 2 * tp_k / max(2 * tp_k + fp_k + fn_k, 1)
        num += n_k * f1_k
        den += n_k
    f1_w = num / max(den, 1)
    return f1_micro, f1_w


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--level", default="study", choices=["study", "image"])
    ap.add_argument("--label", default="", help="这组概率的名字，用于输出")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    df = pd.read_csv(a.probs)
    if "Predict_class" not in df.columns:
        if not a.labels:
            raise SystemExit("probs.csv 无 Predict_class，需给 --labels")
        lab = pd.read_csv(a.labels)[["Dicom_id", "Predict_class"]]
        df = df.merge(lab, on="Dicom_id", how="left", validate="one_to_one")
        if df.Predict_class.isna().any():
            raise SystemExit("标签对齐后有缺失")

    pcols = [f"p{k}" for k in range(1, 11)]
    Y = parse_labels(df["Predict_class"])
    P = df[pcols].to_numpy(np.float64)

    if a.level == "study":
        g = df.groupby("Study_id", sort=False)
        P = pd.DataFrame(P, index=df.index).groupby(df.Study_id.values).mean().to_numpy()
        Y = pd.DataFrame(Y, index=df.index).groupby(df.Study_id.values).max().to_numpy()
        n = len(P)
    else:
        n = len(df)

    roc = np.array([roc_auc_score(Y[:, k], P[:, k]) if Y[:, k].sum() > 0 else np.nan
                    for k in range(10)])
    pr = np.array([average_precision_score(Y[:, k], P[:, k]) if Y[:, k].sum() > 0 else np.nan
                   for k in range(10)])
    roc_m, pr_m = float(np.nanmean(roc)), float(np.nanmean(pr))
    main_score = 0.5 * roc_m + 0.5 * pr_m

    # 全局阈值：0.5 固定 + 扫描最优
    f1_at_05, _ = micro_f1(Y, P, 0.5)
    grid = np.arange(0.02, 0.99, 0.01)
    f1s = np.array([micro_f1(Y, P, t)[0] for t in grid])
    i_best = int(np.argmax(f1s))
    thr_best, f1_best = float(grid[i_best]), float(f1s[i_best])
    # 基线：全判阳性的 F1（低于它说明阈值没意义）
    prev = float(Y.sum() / (Y.shape[0] * 10))
    f1_all_pos = 2 * prev / (prev + 1.0)

    name = a.label or os.path.basename(a.probs)
    print(f"\n===== {name} =====")
    print(f"  样本: {n:,} 个 {'study' if a.level == 'study' else '图像'}")
    print(f"  ROC-AUC 宏平均 = {roc_m:.6f}")
    print(f"  PR-AUC  宏平均 = {pr_m:.6f}")
    print(f"  >>> 主指标 = 0.5*ROC + 0.5*PR = {main_score:.6f}")
    print("  逐类: " + "  ".join(f"c{k+1}: ROC={roc[k]:.3f} PR={pr[k]:.3f}"
                                for k in range(10)))
    print(f"  Gate@0.5      micro-F1 = {f1_at_05:.4f}")
    print(f"  Gate@{thr_best:.2f}    micro-F1 = {f1_best:.4f}  (valid 上扫出，乐观)")
    print(f"  参照：全判阳性 F1 = {f1_all_pos:.4f}，正例率 = {prev*100:.1f}%")

    # 阈值稳定性：半区交叉（一半选阈值，另一半评）
    rs = np.random.default_rng(0)
    idx = rs.permutation(n)
    gains = []
    for _ in range(200):
        h1, h2 = idx[: n // 2], idx[n // 2:]
        best_t, best_v = 0.5, -1
        for t in grid:
            v = micro_f1(Y[h1], P[h1], t)[0]
            if v > best_v:
                best_v, best_t = v, t
        base = micro_f1(Y[h2], P[h2], 0.5)[0]
        gains.append(micro_f1(Y[h2], P[h2], best_t)[0] - base)
    gains = np.array(gains)
    print(f"  阈值半区交叉（vs 固定 0.5）: 均值 {gains.mean():+.4f}  "
          f"中位 {np.median(gains):+.4f}  为正 {(gains>0).mean()*100:.1f}%")

    if a.json_out:
        json.dump({"name": name, "level": a.level, "n": n,
                   "roc_macro": roc_m, "pr_macro": pr_m, "main": main_score,
                   "per_class_roc": roc.tolist(), "per_class_pr": pr.tolist(),
                   "f1_at_0.5": f1_at_05, "thr_best": thr_best, "f1_best": f1_best,
                   "f1_all_positive": f1_all_pos,
                   "thr_halfcv_gain_mean": float(gains.mean())},
                  open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
