"""诊断：fold 5 上"B3 占比最优 0.25"是真的，还是因为那边的 B3 相对更弱？

现象
----
- fold 5（5,771 患者，折诚实模型）：全局 B3 占比最优 **0.25**，50% 明显更差（−0.0017）
- 官方 valid（443 患者，部署模型）：17 档扫描峰在 **50%**

两者矛盾。可能的解释：
  (a) fold 5 那边的 B3（30k 训练）相对更弱 ⇒ 低占比是模型差异，不是真信号
  (b) 443 患者那边峰在 50% 是噪声（曲线本就平：45/50/55 差 0.0002）

本脚本比较两边的"B3 相对 Tiny"强弱。若 fold 5 的 B3 明显更弱，取 (a)。

    python tools/diag_share.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
COLS = [f"p{k}" for k in range(1, 11)]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def sc(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(0.5 * a + 0.5 * q)


def main() -> None:
    # ---------- fold 5 ----------
    PR = os.path.join(ROOT, "runs", "fold5_probs")
    tr = pd.read_csv(os.path.join(ROOT, "merged", "train.csv"), dtype=str)
    fo = pd.read_csv(os.path.join(ROOT, "merged", "folds_merged.csv"), dtype=str)
    f5 = set(fo.loc[fo.fold.astype(str) == "5", "Study_id"])
    sub = tr[tr.Study_id.isin(f5)].reset_index(drop=True)
    lab5 = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab5[i, int(x) - 1] = 1

    def agg5(prob):
        d = pd.DataFrame(prob, columns=COLS)
        d["Study_id"] = sub.Study_id.values
        Pp = d.groupby("Study_id")[COLS].mean()
        L = pd.DataFrame(lab5, columns=list(range(1, 11)))
        L["Study_id"] = sub.Study_id.values
        Ls = L.groupby("Study_id", sort=True).max()
        idx = Ls.index.intersection(Pp.index)
        return Ls.loc[idx].to_numpy(), Pp.loc[idx][COLS].to_numpy(float)

    M5 = {"Tiny448s42": "fh_tiny448_s42_448", "Tiny448s43": "fh_tiny448_s43_448",
          "Tiny512s42": "ctl42_tiny512_512", "B3_384": "fh_b3_384_s42_384"}
    print("  === fold 5 单成员复合")
    r5 = {}
    for n, t in M5.items():
        Y, P = agg5(np.load(os.path.join(PR, f"{t}.npy")))
        r5[n] = sc(Y, P)
        print("    %-12s %.4f" % (n, r5[n]))
    tiny5 = np.mean([r5["Tiny448s42"], r5["Tiny448s43"], r5["Tiny512s42"]])
    gap5 = r5["B3_384"] - tiny5
    print("    Tiny 三只平均 %.4f   B3 减去 Tiny = %+.4f" % (tiny5, gap5))

    # ---------- 官方 valid ----------
    C = os.path.join(ROOT, "runs", "b3_probs")
    ids = pd.read_csv(os.path.join(C, "old_valid__studyids.csv")).Study_id.astype(str)
    ids2 = pd.read_csv(os.path.join(C, "new_valid__studyids.csv")).Study_id.astype(str)
    labv = np.vstack([np.load(os.path.join(C, "old_valid__labels.npy")),
                      np.load(os.path.join(C, "new_valid__labels.npy"))])
    allids = pd.Index(list(ids) + list(ids2))
    P = {}
    for k in ("tiny_s42", "tiny_s43", "tiny_512s42", "b3_new"):
        z1 = np.load(os.path.join(C, f"old_valid__{k}.npz"), allow_pickle=True)
        z2 = np.load(os.path.join(C, f"new_valid__{k}.npz"), allow_pickle=True)
        s = pd.Index(list(z1["study"].astype(str)) + list(z2["study"].astype(str)))
        P[k] = pd.DataFrame(np.vstack([z1["prob"], z2["prob"]]), columns=COLS, index=s)
    idx = allids
    for k in P:
        idx = idx.intersection(P[k].index)
    Yv = pd.DataFrame(labv, columns=list(range(1, 11)), index=allids).loc[idx].to_numpy()
    Pv = {k: P[k].loc[idx].to_numpy(float) for k in P}
    print("\n  === 官方 valid 单成员复合")
    r = {}
    for k, disp in (("tiny_s42", "Tiny448s42"), ("tiny_s43", "Tiny448s43"),
                    ("tiny_512s42", "Tiny512s42"), ("b3_new", "B3_merged")):
        r[disp] = sc(Yv, Pv[k])
        print("    %-12s %.4f" % (disp, r[disp]))
    tinyv = np.mean([r["Tiny448s42"], r["Tiny448s43"], r["Tiny512s42"]])
    gapv = r["B3_merged"] - tinyv
    print("    Tiny 三只平均 %.4f   B3 减去 Tiny = %+.4f" % (tinyv, gapv))

    print("\n  === 判定")
    print("    fold 5 的 B3-Tiny 差: %+.4f" % gap5)
    print("    官方valid 的 B3-Tiny 差: %+.4f" % gapv)
    print("    两者差: %+.4f" % (gap5 - gapv))
    if abs(gap5 - gapv) > 0.004:
        print("    ⇒ 两边的 B3 相对强弱明显不同 ⇒ fold 5 的低占比很可能是【模型差异】，"
              "不能直接搬到部署模型上")
    else:
        print("    ⇒ 两边 B3 的相对强弱接近 ⇒ fold 5 的低占比可能是【真信号】，"
              "官方valid 的 50% 峰是 443 患者的噪声")


if __name__ == "__main__":
    main()
