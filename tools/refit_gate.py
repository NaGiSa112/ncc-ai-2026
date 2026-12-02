"""阶段 C：为任意候选配置重冻结 Gate。

用法
----
    # 1) 先把候选配置写成 spec 目录，跑正式入口（score_via_official_entry.py 的产
    #    出会落在 runs/entry_*/out_{old,new}_valid/submission.csv）
    # 2) 再跑本脚本，它读最近一次 entry_* 的输出，扫 Gate 并给建议
    python tools/refit_gate.py

Gate 只影响副指标（support-weighted F1），**不影响主指标**（AUC/AP 是纯排序指标）。
但在主指标相同时按副指标排名，所以该冻结就冻结。
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
COLS = [f"p{k}" for k in range(1, 11)]
OUT = os.path.join(ROOT, "reports", "Gate重冻结_最新.json")

sys.path.insert(0, os.path.join(ROOT, "tools"))
from score_official import f1_at            # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def labels_study(csv_path):
    df = pd.read_csv(csv_path, dtype=str)
    lab = np.zeros((len(df), 10), dtype=int)
    for i, s in enumerate(df.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    out = pd.DataFrame(lab, columns=list(range(1, 11)))
    out["Study_id"] = df.Study_id.values
    agg = {c: "max" for c in range(1, 11)}
    return out.groupby("Study_id", sort=True).agg(agg)


def read_sub(path):
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    h = [x.strip() for x in rows[0]]
    i_s, i_c, i_p = h.index("Study_id"), h.index("Predict_class"), h.index("Probability")
    acc = {}
    for r in rows[1:]:
        acc.setdefault(r[i_s], np.zeros(10))[int(r[i_c]) - 1] = float(r[i_p])
    return pd.DataFrame.from_dict(acc, orient="index", columns=COLS)


def main() -> None:
    cands = sorted(glob.glob(os.path.join(ROOT, "runs", "entry_*")),
                   key=os.path.getmtime, reverse=True)
    if not cands:
        raise SystemExit("找不到 entry_* 目录，请先跑 score_via_official_entry.py")
    work = cands[0]
    print(f"  使用 {os.path.relpath(work, ROOT)}（最近一次正式入口输出）")

    data, parts = {}, {}
    for setname, root in (("old_valid", os.path.join(ROOT, "cxr_first")),
                          ("new_valid", os.path.join(ROOT, "国赛数据", "人工智能_决赛"))):
        sub = os.path.join(work, f"out_{setname}", "submission.csv")
        if not os.path.exists(sub):
            raise SystemExit(f"缺 {sub}")
        gm = read_sub(sub)
        lab = labels_study(os.path.join(root, "valid.csv"))
        idx = lab.index.intersection(gm.index)
        data[setname] = (gm.loc[idx][COLS].to_numpy(float),
                         lab.loc[idx][list(range(1, 11))].to_numpy())
        parts[setname] = (gm, lab, idx)
        print(f"  {setname}: {len(idx)} 检查")

    gm = pd.concat([parts["old_valid"][0], parts["new_valid"][0]])
    lab = pd.concat([parts["old_valid"][1], parts["new_valid"][1]])
    idx = lab.index.intersection(gm.index)
    data["merged"] = (gm.loc[idx][COLS].to_numpy(float),
                      lab.loc[idx][list(range(1, 11))].to_numpy())

    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    res = {}
    print("\n  %-11s %-8s %-10s %-10s" % ("评估集", "最优门", "最优F1", "0.36处F1"))
    for k, (P, Y) in data.items():
        f1s = np.array([f1_at(Y, P, g) for g in grid])
        i = int(np.argmax(f1s))
        res[k] = {"best_gate": float(grid[i]), "best_f1": float(f1s[i]),
                  "f1_at_0.36": float(f1_at(Y, P, 0.36)),
                  "curve": {str(g): float(v) for g, v in zip(grid, f1s)}}
        print("  %-11s %-8.2f %-10.6f %.6f"
              % (k, grid[i], f1s[i], res[k]["f1_at_0.36"]))

    mg = res["merged"]["best_gate"]
    print(f"\n  ⇒ 合并集最优 Gate = {mg:.2f}（F1 {res['merged']['best_f1']:.6f}）")
    print("  === 与上一版（q2，Gate=0.36，合并 F1 0.586502）对比")
    print(f"     新配置 @0.36: {res['merged']['f1_at_0.36']:.6f}"
          f"   @最优门 {mg:.2f}: {res['merged']['best_f1']:.6f}")
    ok = res["merged"]["best_f1"] >= 0.586502
    print(f"     验收（F1 ≥ 0.5867）：{'✅ 通过' if ok else '⚠️ 未达，但 Gate 只影响副指标'}")

    print("\n  === 合并集 F1 曲线（最优门 ±0.15）")
    for g in np.arange(max(0.05, mg - 0.15), min(0.95, mg + 0.16), 0.05):
        v = res["merged"]["curve"].get(str(round(g, 2)))
        if v is not None:
            print(f"     gate={g:.2f}  F1={v:.6f}")

    res["recommended_gate"] = mg
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")
    print(f"\n  ⇒ 建议把 GATE_THRESHOLD 设为 {mg:.2f}")


if __name__ == "__main__":
    main()
