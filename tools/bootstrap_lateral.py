"""侧位权重 A/B 的患者级配对 bootstrap（R2 设计里的最后一道判据）。

判定标准（R2 给）：旧、新同向为正，**且合并区间支持**。
本脚本在合并集上按患者重抽（保留该患者全部检查），重算 A/B 两臂的主指标差。

    python tools/bootstrap_lateral.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
PROB = os.path.join(ROOT, "runs", "entry_lateral_probs")
OUT = os.path.join(ROOT, "reports", "侧位权重_bootstrap.json")
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")
LAT_W = 0.2
SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]
COLS = [f"p{k}" for k in range(1, 11)]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap       # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def is_lat(v):
    return str(v or "").strip().upper().replace(" ", "") in LAT


def build():
    ys, studies, subjects = [], [], []
    pa, pb = [], []
    for setname, root in SETS:
        df = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        prob = np.load(os.path.join(PROB, f"{setname}__img.npy"))
        assert len(df) == len(prob), (setname, len(df), len(prob))
        w = np.array([LAT_W if is_lat(v) else 1.0 for v in df.ViewPosition.values])

        # 标签（逐图 → study 级 max）
        lab = np.zeros((len(df), 10), dtype=int)
        for i, s in enumerate(df.Predict_class):
            for x in str(s).replace(" ", "").split(";"):
                if x.strip().isdigit():
                    lab[i, int(x) - 1] = 1
        L = pd.DataFrame(lab, columns=list(range(1, 11)))
        L["Study_id"] = df.Study_id.values
        Ls = L.groupby("Study_id", sort=True).max()

        # A：等权；B：加权
        P = pd.DataFrame(prob, columns=COLS)
        P["Study_id"] = df.Study_id.values
        A = P.groupby("Study_id").mean()
        Pw = P.copy()
        Pw[COLS] = Pw[COLS].mul(w, axis=0)
        num = Pw.groupby("Study_id")[COLS].sum()
        den = pd.DataFrame({"Study_id": df.Study_id.values, "_w": w}).groupby("Study_id")["_w"].sum()
        B = num.div(den, axis=0)
        idx = Ls.index.intersection(A.index).intersection(B.index)
        ys.append(Ls.loc[idx].to_numpy())
        pa.append(A.loc[idx][COLS].to_numpy(float))
        pb.append(B.loc[idx][COLS].to_numpy(float))
        subj = df.groupby("Study_id")["Subject_id"].first()
        subjects.append(subj.loc[idx])
        studies.append(idx)
    allidx = pd.Index(list(studies[0]) + list(studies[1]))
    return (np.vstack(ys), np.vstack(pa), np.vstack(pb),
            pd.concat(subjects), allidx)


def score(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return 0.5 * a + 0.5 * q


def main():
    Y, PA, PB, subj, _ = build()
    n_pat = subj.nunique()
    d0 = score(Y, PB) - score(Y, PA)
    print(f"  评估集 {len(Y)} 检查 / {n_pat} 患者")
    print(f"  点估计 Δ = {d0:+.6f}\n")

    rng = np.random.default_rng(20261203)
    pats = subj.values
    uniq = np.unique(pats)
    pos = {p: np.where(pats == p)[0] for p in uniq}
    ds = []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pos[p] for p in pick])
        ds.append(score(Y[rows], PB[rows]) - score(Y[rows], PA[rows]))
    ds = np.array(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print("  === 患者级配对 bootstrap（2,000 次）")
    print(f"    Δ 均值 {ds.mean():+.6f}   95% 区间 [{lo:+.6f}, {hi:+.6f}]")
    print(f"    P(Δ>0) = {(ds > 0).mean()*100:.1f}%")
    print(f"    {'✅ 区间不跨 0' if lo > 0 else '⚠️ 区间跨 0'}")
    json.dump({"n_study": int(len(Y)), "n_patient": int(n_pat), "delta": float(d0),
               "ci95": [float(lo), float(hi)], "p_gt0": float((ds > 0).mean())},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
