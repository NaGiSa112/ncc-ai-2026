"""用已保存的换槽概率，补出「合并 valid」的结果（纯 CPU，不占 GPU）。

`tools/eval_tiny_swap.py` 在合并步骤因索引拼接报错，但两批的概率已经落盘：
    runs/swap_old_valid_{old,new}.csv     旧 valid 859 检查
    runs/swap_new_valid_{old,new}.csv     新 valid 700 检查
本脚本把它们拼起来算 1,559 检查的主指标 + 患者级 bootstrap。

    python tools/merge_swap_eval.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
COLS = [f"p{k}" for k in range(1, 11)]
N_BOOT, SEED = 2000, 20261126
OUT = os.path.join(ROOT, "reports", "国赛换槽_合并valid_2026-12-02.json")

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap, score            # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def labels_study(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str)
    lab = np.zeros((len(df), 10), dtype=int)
    for i, s in enumerate(df.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    out = pd.DataFrame(lab, columns=list(range(1, 11)))
    out["Study_id"] = df.Study_id.values
    out["_sub"] = df.Subject_id.values
    agg = {c: "max" for c in range(1, 11)}
    agg["_sub"] = "first"
    return out.groupby("Study_id", sort=True).agg(agg)


def main() -> None:
    parts_old, parts_new, parts_lab = [], [], []
    for tag, root, prob_old, prob_new in (
            ("old_valid", os.path.join(ROOT, "cxr_first"),
             "swap_old_valid_old.csv", "swap_old_valid_new.csv"),
            ("new_valid", os.path.join(ROOT, "gvalid_root"),
             "swap_new_valid_old.csv", "swap_new_valid_new.csv")):
        po = pd.read_csv(os.path.join(ROOT, "runs", prob_old), index_col=0)
        pn = pd.read_csv(os.path.join(ROOT, "runs", prob_new), index_col=0)
        po.index = po.index.astype(str)
        pn.index = pn.index.astype(str)
        lab = labels_study(os.path.join(root, "valid.csv"))
        lab.index = lab.index.astype(str)
        common = po.index.intersection(pn.index).intersection(lab.index)
        print(f"  {tag}: 概率 {len(po)}/{len(pn)}，标签 {len(lab)}，交集 {len(common)}")
        parts_old.append(po.loc[common])
        parts_new.append(pn.loc[common])
        parts_lab.append(lab.loc[common])

    Po = pd.concat(parts_old); Pn = pd.concat(parts_new); L = pd.concat(parts_lab)
    Y = L[list(range(1, 11))].to_numpy()
    subj = L["_sub"].to_numpy()
    A = Po[COLS].to_numpy(float); B = Pn[COLS].to_numpy(float)
    ro, rn = score(A, Y), score(B, Y)
    by = {}
    for i, s in enumerate(subj):
        by.setdefault(s, []).append(i)
    pl = np.array(sorted(by))
    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT)
    for t in range(N_BOOT):
        pick = rng.choice(pl, size=len(pl), replace=True)
        sel = np.concatenate([by[s] for s in pick])
        y = Y[sel]
        a0 = np.nanmean([auc(y[:, c], A[sel, c]) for c in range(9)])
        a1 = np.nanmean([auc(y[:, c], B[sel, c]) for c in range(9)])
        q0 = np.nanmean([ap(y[:, c], A[sel, c]) for c in range(9)])
        q1 = np.nanmean([ap(y[:, c], B[sel, c]) for c in range(9)])
        boot[t] = 0.5 * (a1 - a0) + 0.5 * (q1 - q0)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    print(f"\n  === 合并 valid（{len(Y)} 检查 / {len(pl)} 患者）")
    print(f"     旧臂 {ro['composite']:.6f}   新臂 {rn['composite']:.6f}   "
          f"Δ {rn['composite']-ro['composite']:+.6f}  [{lo:+.6f}, {hi:+.6f}]  "
          f"{'✅整段>0' if lo > 0 else ('❌整段<0' if hi < 0 else '跨0')}")
    print(f"     宏AUC {ro['macro_auc']:.6f} → {rn['macro_auc']:.6f} "
          f"({rn['macro_auc']-ro['macro_auc']:+.6f})")
    print(f"     宏PR  {ro['macro_ap']:.6f} → {rn['macro_ap']:.6f} "
          f"({rn['macro_ap']-ro['macro_ap']:+.6f})")
    for c in (1, 4, 8):
        print(f"     类{c} AP {ro['per_class'][c]['ap']:.4f} → {rn['per_class'][c]['ap']:.4f}")
    json.dump({"n_study": int(len(Y)), "n_patient": int(len(pl)),
               "old": ro, "new": rn, "delta": rn["composite"] - ro["composite"],
               "ci95": [lo, hi]},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
