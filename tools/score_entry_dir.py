"""从入口产出的 submission.csv 算国赛主指标（类 1-9）。

用于验收 v6（侧位加权）是否复现离线计算的 0.614822。

    python tools/score_entry_dir.py v6_entry_old v6_entry_new
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
COLS = [f"p{k}" for k in range(1, 11)]
SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def labels(root):
    d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
    lab = np.zeros((len(d), 10), dtype=int)
    for i, s in enumerate(d.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    o = pd.DataFrame(lab, columns=list(range(1, 11)))
    o["Study_id"] = d.Study_id.values
    return o.groupby("Study_id", sort=True).max()


def load(d, root):
    f = os.path.join(RUNS, d, "submission.csv")
    t = pd.read_csv(f, dtype={"Study_id": str})
    gate = float(pd.to_numeric(t["Gate"], errors="coerce").dropna().iloc[0]) if "Gate" in t else float("nan")
    w = t.pivot_table(index="Study_id", columns="Predict_class", values="Probability",
                      aggfunc="first").reindex(columns=list(range(1, 11)))
    lab = labels(root)
    idx = lab.index.intersection(w.index)
    return lab.loc[idx].to_numpy(), w.loc[idx].to_numpy(float), gate, len(idx)


def score(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def main() -> None:
    tags = sys.argv[1:] or ["v6_entry_old", "v6_entry_new"]
    Ys, Ps = [], []
    print("  %-10s %-6s %-10s %-10s %-10s %s" % ("评估集", "n", "宏AUC", "宏PR", "主指标", "Gate"))
    for d, (setname, root) in zip(tags, SETS):
        Y, P, gate, n = load(d, root)
        a, q, c = score(Y, P)
        print("  %-10s %-6d %-10.6f %-10.6f %-10.6f %.3f" % (setname, n, a, q, c, gate))
        Ys.append(Y)
        Ps.append(P)
    Y = np.vstack(Ys)
    P = np.vstack(Ps)
    a, q, c = score(Y, P)
    print("  %-10s %-6d %-10.6f %-10.6f %-10.6f" % ("合并", len(Y), a, q, c))


if __name__ == "__main__":
    main()
