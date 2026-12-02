"""按国赛口径给一份提交打分（本地复刻官方评分逻辑）。

官方口径（逐条对应）
--------------------
主指标 = 0.5 × 宏平均 ROC-AUC + 0.5 × 宏平均 PR-AUC
    * 只算第 1–9 类（第 10 类不参与）；
    * 某类在评测集中全阴或全阳 → 该类从平均中跳过（分子分母都不计）；
    * PR-AUC 用 `sklearn.metrics.average_precision_score`（非插值 AP）；
    * 样本单位 = **study**（检查）。
副指标 = support-weighted F1
    * 用一个全局阈值 Gate 把概率二值化；
    * 各类算 F1_i，权重 = Ni / Ntotal，Ni 为该类真实阳性检查数，Ntotal = 九类阳性数之和；
    * Gate 默认 0.5，自定义值写在 submission.csv 第一行的 Gate 列。
排名：先主指标，主指标相同再看副指标。

两项硬门槛（任一不过 → 当次不出分）
    * 耗时：cost.json 的 avg_cost ≤ 100 ms/study
    * 体积：推理实际加载的权重 + 必要配套文件，解压后 ≤ 500 MB

用法
----
    python tools/score_official.py \
        --submission out_oldvalid_2tiny_b3/submission.csv \
        --meta valid_meta.csv \
        --cost-json out_oldvalid_2tiny_b3/cost.json \
        --model-dir 国赛/提交材料_草稿/model

    # 只看指标、不给 cost/size：
    python tools/score_official.py --submission sub.csv --meta meta.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
OUT = os.path.join(ROOT, "reports", "官方口径评分_2026-12-01.json")
N_SCORED = 9            # 1..9 参与
SUB_COLS = ["Study_id", "Predict_class", "Probability", "Gate"]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ---------- 指标 ----------
def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    o = np.argsort(p); r = np.empty(len(p), float); r[o] = np.arange(1, len(p) + 1)
    q = y > 0; n1, n0 = int(q.sum()), int((~q).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[q].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    """非插值 AP，等价 sklearn.average_precision_score。"""
    o = np.argsort(-p, kind="mergesort")
    y = y[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(int(y.sum()), 1)
    drec = np.diff(np.concatenate([[0.0], rec]))
    return float((prec * drec).sum())


def f1_at(y: np.ndarray, p: np.ndarray, gate: float) -> float:
    b = (p >= gate).astype(int)
    tp = int(((b == 1) & (y == 1)).sum())
    fp = int(((b == 1) & (y == 0)).sum())
    fn = int(((b == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1)


def read_submission(path: str):
    """返回 (宽表 P[n_study,10], Gate 值, 格式校验信息)。"""
    df = pd.read_csv(path)
    chk = {"columns": list(df.columns), "columns_ok": list(df.columns) == SUB_COLS,
           "rows": int(len(df))}
    if not chk["columns_ok"]:
        chk["warning"] = f"列应为 {SUB_COLS}，实际 {list(df.columns)}"
    gate = np.nan
    if "Gate" in df.columns and len(df):
        g = pd.to_numeric(df["Gate"], errors="coerce")
        gate = float(g.iloc[0]) if pd.notna(g.iloc[0]) else np.nan
        n_extra = int(g.iloc[1:].notna().sum())
        chk["gate_only_first_row"] = (n_extra == 0)
        if n_extra:
            chk["gate_extra_rows"] = n_extra
    w = df.pivot_table(index="Study_id", columns="Predict_class",
                       values="Probability", aggfunc="first")
    chk["n_study"] = int(len(w))
    chk["ten_classes_per_study"] = bool(
        (df.groupby("Study_id").size() == 10).all() and set(w.columns) == set(range(1, 11)))
    chk["prob_in_0_1"] = bool(((df.Probability >= 0) & (df.Probability <= 1)).all())
    w = w.reindex(columns=list(range(1, 11)))
    return w, gate, chk


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--submission", required=True)
    ap_.add_argument("--meta", required=True, help="含 Study_id 与 Predict_class 的官方 csv")
    ap_.add_argument("--cost-json", default="")
    ap_.add_argument("--model-dir", default="")
    a = ap_.parse_args()

    meta = pd.read_csv(a.meta, dtype=str)
    if "Predict_class" not in meta.columns:
        raise SystemExit("meta 缺 Predict_class 列")
    lab = np.zeros((len(meta), 10), dtype=int)
    for i, s in enumerate(meta.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    lab = pd.DataFrame(lab, columns=list(range(1, 11)))
    lab["Study_id"] = meta.Study_id.values
    Y_lab = lab.groupby("Study_id").max()

    W, gate_used, chk = read_submission(a.submission)
    idx = Y_lab.index.intersection(W.index)
    if len(idx) == 0:
        raise SystemExit("提交与标签的 Study_id 完全不重合")
    Y = Y_lab.loc[idx].to_numpy()
    P = W.loc[idx].to_numpy(float)

    # ---- 主指标 ----
    per, aucs, aps = {}, [], []
    for c in range(10):
        y, p = Y[:, c], P[:, c]
        pos, n = int(y.sum()), len(y)
        skipped = not (c < N_SCORED and 0 < pos < n)
        auc = roc_auc(y, p) if 0 < pos < n else float("nan")
        ap = average_precision(y, p) if 0 < pos < n else float("nan")
        per[c + 1] = {"pos": pos, "auc": auc, "ap": ap,
                      "scored": bool(c < N_SCORED and 0 < pos < n)}
        if not skipped:
            aucs.append(auc); aps.append(ap)
    macro_auc = float(np.mean(aucs)); macro_ap = float(np.mean(aps))
    composite = 0.5 * macro_auc + 0.5 * macro_ap

    # ---- 副指标（support-weighted F1） ----
    gate = gate_used if np.isfinite(gate_used) else 0.5
    N = np.array([int(Y[:, c].sum()) for c in range(N_SCORED)], dtype=float)
    Ntot = N.sum()
    f1s = np.array([f1_at(Y[:, c], P[:, c], gate) for c in range(N_SCORED)])
    swf1 = float(((N / max(Ntot, 1)) * f1s).sum())

    print(f"\n  === 提交：{os.path.basename(os.path.dirname(a.submission)) or a.submission}")
    print("  %-4s %6s %9s %9s %6s" % ("类", "阳性", "AUC", "PR-AUC", "计分"))
    for c in range(1, 11):
        d = per[c]
        print("  %-4d %6d %9.4f %9.4f %6s" % (c, d["pos"], d["auc"], d["ap"],
                                              "✅" if d["scored"] else "跳过"))
    print(f"\n  九类宏 AUC   = {macro_auc:.6f}")
    print(f"  九类宏 PR-AUC= {macro_ap:.6f}")
    print(f"  **主指标     = {composite:.6f}**")
    print(f"  副指标：Gate={gate}  加权 F1 = {swf1:.6f}")
    print(f"    每类 F1: " + " ".join(f"{c}:{f1s[c-1]:.3f}" for c in range(1, 10)))

    # ---- 硬门槛 ----
    gates = {}
    if a.cost_json and os.path.exists(a.cost_json):
        c = json.load(open(a.cost_json, encoding="utf-8"))
        gates["avg_cost_ms"] = c.get("avg_cost")
        gates["avg_cost_pass"] = bool(c.get("avg_cost", 1e9) <= 100.0)
        print(f"\n  耗时门槛：avg_cost={c.get('avg_cost')} ms "
              f"({'✅通过' if gates['avg_cost_pass'] else '❌超限'}，限 100 ms)")
    if a.model_dir and os.path.isdir(a.model_dir):
        # 官方口径：按"推理时实际加载的权重"去重后求和。
        # 因此若 model_dir 里有 deploy.json，只统计它列出的成员文件 + 该 json 本身；
        # 否则退化为统计整个目录。
        spec_path = os.path.join(a.model_dir, "deploy.json")
        wanted = None
        if os.path.exists(spec_path):
            try:
                sp = json.load(open(spec_path, encoding="utf-8"))
                wanted = {os.path.basename(m["ckpt"].replace("\\", "/")) for m in sp["members"]}
                wanted.add("deploy.json")
            except Exception:
                wanted = None
        fs = []
        for f in sorted(os.listdir(a.model_dir)):
            p = os.path.join(a.model_dir, f)
            if not os.path.isfile(p):
                continue
            if not any(f.endswith(x) for x in (".pt", ".json", ".npz", ".npy")):
                continue
            if wanted is not None and f not in wanted:
                continue
            fs.append((f, os.path.getsize(p)))
        if wanted is not None:
            print(f"  体积口径：只算 deploy.json 实际加载的 {len(wanted)} 个文件（官方按实际加载去重）")
        tot = sum(s for _, s in fs)
        gates["model_files"] = [(f, round(s / 1e6, 1)) for f, s in fs]
        gates["model_mb"] = round(tot / 1e6, 1)
        gates["model_size_pass"] = bool(tot <= 500e6)
        print(f"  体积门槛：{tot/1e6:.1f} MB "
              f"({'✅通过' if gates['model_size_pass'] else '❌超限'}，限 500 MB)")
        big = [f"{f}:{s/1e6:.0f}MB" for f, s in fs if s > 50e6]
        print(f"    {big}")

    # ---- 格式 ----
    print(f"\n  格式校验：{'✅' if chk['columns_ok'] and chk['ten_classes_per_study'] and chk['prob_in_0_1'] else '⚠️'}"
          f" 列={chk['columns_ok']} 每 study 10 行={chk['ten_classes_per_study']} "
          f"概率∈[0,1]={chk['prob_in_0_1']} Gate仅首行={chk.get('gate_only_first_row', '—')}")
    if chk.get("warning"):
        print(f"    ⚠️ {chk['warning']}")

    # ---- Gate 扫描（只影响副指标；确认主指标不变） ----
    sweep = []
    for g in np.arange(0.05, 0.96, 0.05):
        f1g = np.array([f1_at(Y[:, c], P[:, c], float(g)) for c in range(N_SCORED)])
        sweep.append((round(float(g), 2), float(((N / max(Ntot, 1)) * f1g).sum())))
    best = max(sweep, key=lambda x: x[1])
    print(f"\n  === Gate 扫描（副指标）：最优 Gate={best[0]} → 加权F1 {best[1]:.6f}"
          f"（当前 {gate} → {swf1:.6f}）")
    print("    " + "  ".join(f"{g}:{v:.4f}" for g, v in sweep[::2]))

    res = {"submission": a.submission, "n_study": int(len(idx)),
           "gate_sweep": sweep, "best_gate": best[0], "best_sw_f1": best[1],
           "per_class": per, "macro_auc": macro_auc, "macro_ap": macro_ap,
           "composite": composite, "gate": gate, "support_weighted_f1": swf1,
           "per_class_f1": {c: float(f1s[c - 1]) for c in range(1, 10)},
           "hard_gates": gates, "format": chk}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    prev = {}
    if os.path.exists(OUT):
        try:
            prev = json.load(open(OUT, encoding="utf-8"))
        except Exception:
            prev = {}
    prev[os.path.basename(a.submission) + "|" + os.path.basename(os.path.dirname(a.submission))] = res
    json.dump(prev, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
