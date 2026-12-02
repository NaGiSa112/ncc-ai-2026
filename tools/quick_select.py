"""候选配置的快速精度选型（PIL 路径，与正式入口差 ≤5e-4）。

方法论
------
正式入口每配置要跑两次（旧/新 valid），本地 Windows 因中文路径走全分辨率兜底，
一次 5-8 分钟。但已验证：正式入口与 PIL 路径的分数差 ≤ 0.0005。
因此**用快路径做选型，只对最终赢家做一次正式入口复核**。

    python tools/quick_select.py Q1_2x448_tta_r15 Q2_3x448_r15 ...
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = r"E:\挑战赛"
GVAL_ROOT = os.path.join(ROOT, "gvalid_root")
COLS = [f"p{k}" for k in range(1, 11)]
GATE = 0.36

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from cxr.cache import load_square                        # noqa: E402
from cxr.infer import preprocess                          # noqa: E402
from guosai_metric import auc, ap, score                  # noqa: E402
from score_official import f1_at                          # noqa: E402
from cxr.deploy import EnsemblePredictor                  # noqa: E402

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
    out["_sub"] = df.Subject_id.values
    agg = {c: "max" for c in range(1, 11)}
    agg["_sub"] = "first"
    return out.groupby("Study_id", sort=True).agg(agg)


def predict_spec(spec_path, root, df, batch=12):
    pred = EnsemblePredictor(spec_path, device="cuda")
    pred.amp = "fp16"
    rows = list(df.itertuples())
    paths = [os.path.join(root, "valid", r.Subject_id, r.Study_id, f"{r.Dicom_id}.jpg")
             for r in rows]
    n = len(paths)
    acc = np.zeros((n, 10)); acc_sq = np.zeros_like(acc); ws = 0.0
    for m in pred.models:
        net = m["model"]
        for i0 in range(0, n, batch):
            xs = [preprocess(load_square(p, m["cache_size"]), m["img_size"], m["norm"])
                  for p in paths[i0:i0 + batch]]
            x = torch.stack(xs).to("cuda")
            B = x.shape[0]
            xb = torch.cat([x, torch.flip(x, dims=[-1])], 0) if m["tta"] else x
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                lg = net(xb)
            if isinstance(lg, (tuple, list)):
                lg = lg[0]
            p = torch.sigmoid(lg.float()).cpu().numpy()
            if m["tta"]:
                p = (p[:B] + p[B:]) / 2.0
            acc[i0:i0 + B] += m["weight"] * p
            acc_sq[i0:i0 + B] += m["weight"] * np.square(p)
        ws += m["weight"]
    fused = 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(acc_sq / ws, 0.0))
    g = pd.DataFrame(fused, columns=COLS); g["Study_id"] = df.Study_id.values
    gm = g.groupby("Study_id").mean()
    del pred
    torch.cuda.empty_cache()
    return gm


def main() -> None:
    tags = sys.argv[1:]
    if not tags:
        raise SystemExit("用法: quick_select.py <tag> [tag ...]")
    sets = [("old_valid", os.path.join(ROOT, "cxr_first")), ("new_valid", GVAL_ROOT)]
    out = {}
    for tag in tags:
        spec = None
        for base in (os.path.join(ROOT, "runs", "specs_hetero"),
                     os.path.join(ROOT, "runs", "specs_final"),
                     os.path.join(ROOT, "runs", "specs_benchoff")):
            c = os.path.join(base, f"{tag}.json")
            if os.path.exists(c):
                spec = c
                break
        if spec is None:
            print(f"  [skip] {tag}: 找不到 spec")
            continue
        store = {}
        for setname, root in sets:
            df = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
            store[setname] = predict_spec(spec, root, df)
        lab = {s: labels_study(os.path.join(r, "valid.csv")) for s, r in sets}
        res = {}
        for s in ("old_valid", "new_valid"):
            gm, lb = store[s], lab[s]
            idx = lb.index.intersection(gm.index)
            Y = lb.loc[idx][list(range(1, 11))].to_numpy()
            P = gm.loc[idx][COLS].to_numpy(float)
            r = score(P, Y)
            res[s] = {"composite": r["composite"], "f1": float(f1_at(Y, P, GATE))}
        gm = pd.concat([store["old_valid"], store["new_valid"]])
        lb = pd.concat([lab["old_valid"], lab["new_valid"]])
        idx = lb.index.intersection(gm.index)
        Y = lb.loc[idx][list(range(1, 11))].to_numpy()
        P = gm.loc[idx][COLS].to_numpy(float)
        r = score(P, Y)
        res["merged"] = {"composite": r["composite"], "f1": float(f1_at(Y, P, GATE))}
        out[tag] = res
        print(f"  {tag:<22} 旧 {res['old_valid']['composite']:.6f}  "
              f"新 {res['new_valid']['composite']:.6f}  合并 {res['merged']['composite']:.6f}  "
              f"F1 {res['merged']['f1']:.6f}", flush=True)
    p = os.path.join(ROOT, "reports", "quick_select.json")
    old = {}
    if os.path.exists(p):
        try:
            old = json.load(open(p, encoding="utf-8"))
        except Exception:
            old = {}
    old.update(out)
    json.dump(old, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  === 累计排序（按合并 composite）")
    for k, v in sorted(old.items(), key=lambda kv: -kv[1]["merged"]["composite"]):
        print(f"    {k:<22} {v['merged']['composite']:.6f}")
    print(f"\n  [wrote] {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    main()
