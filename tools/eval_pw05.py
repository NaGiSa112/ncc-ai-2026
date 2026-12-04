"""稀有类加权臂在 fold 5 尺子上的评估（单槽替换 + 逐类 AP）。

设计
----
对照：4 成员 = [fh_tiny448_s42, fh_tiny448_s43, ctl42_tiny512, fh_b3_384_s42]
实验：把第一个槽换成 `fh_tiny448_s42_pw05`，其余三个不动
⇒ 单变量：是否有逐类 pos_weight

评估
----
- 复合主指标（fold 5，8,000 study / 5,771 患者）
- **逐类 AP**（重点 c1 / c2 / c3 —— 稀有类加权应该主要影响它们）
- 患者级配对 bootstrap
- 判定：按 MDE ≈ 0.0027（fold 5 的配对分辨力）

    python tools/eval_pw05.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
PROBS = os.path.join(RUNS, "fold5_probs")
CACHE = os.path.join(ROOT, "cache_merged512", "train_512.npy")
CACHE_JSON = os.path.join(ROOT, "cache_merged512", "train_512.json")
TRAIN = os.path.join(ROOT, "merged", "train.csv")
FOLDS = os.path.join(ROOT, "merged", "folds_merged.csv")
OUT = os.path.join(ROOT, "reports", "稀有类加权_fold5.json")
COLS = [f"p{k}" for k in range(1, 11)]
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")

BASE = [("fh_tiny448_s42_448", 1 / 6), ("fh_tiny448_s43_448", 1 / 6),
        ("ctl42_tiny512_512", 1 / 6), ("fh_b3_384_s42_384", 0.5)]
PW_TAG = "fh_tiny448_s42_pw05_448"

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def infer_pw():
    fp = os.path.join(PROBS, f"{PW_TAG}.npy")
    if os.path.exists(fp):
        print(f"  [cache] {PW_TAG}")
        return np.load(fp)
    ck = os.path.join(RUNS, "fh_tiny448_s42_pw05", "last.pt")
    if not os.path.exists(ck):
        raise SystemExit(f"缺 pw05 权重: {ck}（训练还没完成？）")
    from cxr.deploy import EnsemblePredictor
    from cxr.infer import preprocess
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16",
            "members": [{"name": "pw05", "ckpt": ck, "img_size": 448,
                         "cache_size": 512, "norm": "per_image", "tta": False, "weight": 1.0}]}
    tmp = os.path.join(RUNS, "_tmp_pw05.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"))
    pred = EnsemblePredictor(tmp, device="cuda")
    model = pred.models[0]["model"]

    meta = json.load(open(CACHE_JSON, encoding="utf-8"))
    pos = {d: i for i, d in enumerate(meta["dicom_ids"])}
    tr = pd.read_csv(TRAIN, dtype=str)
    fo = pd.read_csv(FOLDS, dtype=str)
    f5 = set(fo.loc[fo["fold"].astype(str) == "5", "Study_id"])
    sub = tr[tr.Study_id.isin(f5)].reset_index(drop=True)
    idx = np.array([pos[d] for d in sub.Dicom_id.values])
    arr = np.load(CACHE, mmap_mode="r")
    out = np.zeros((len(idx), 10), dtype=np.float64)
    t0 = time.time()
    for i0 in range(0, len(idx), 32):
        sl = idx[i0:i0 + 32]
        xs = [preprocess(np.ascontiguousarray(arr[j]), 448, "per_image") for j in sl]
        x = torch.stack(xs).cuda().float()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            lg = model(x)
        if isinstance(lg, (tuple, list)):
            lg = lg[0]
        out[i0:i0 + len(sl)] = torch.sigmoid(lg.float()).cpu().numpy()
    np.save(fp, out)
    print(f"  [done ] {PW_TAG}  {out.shape}  {time.time()-t0:.1f}s")
    return out


def load_all():
    tr = pd.read_csv(TRAIN, dtype=str)
    fo = pd.read_csv(FOLDS, dtype=str)
    f5 = set(fo.loc[fo["fold"].astype(str) == "5", "Study_id"])
    sub = tr[tr.Study_id.isin(f5)].reset_index(drop=True)
    P = {t: np.load(os.path.join(PROBS, f"{t}.npy")) for t, _ in BASE}
    P[PW_TAG] = infer_pw()
    labels = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                labels[i, int(x) - 1] = 1
    lat = np.array([str(v or "").strip().upper().replace(" ", "") in LAT
                    for v in sub.ViewPosition.values])
    return sub, labels, lat, P


def fuse(P, members):
    acc = sq = None
    ws = 0.0
    for t, w in members:
        p = P[t]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def agg(labels, prob, sid, lat, lat_w=0.2):
    w = np.where(lat, lat_w, 1.0)
    d = pd.DataFrame(prob, columns=COLS)
    d["Study_id"] = sid
    d["_w"] = w
    num = d[COLS].mul(d["_w"], axis=0).groupby(d["Study_id"]).sum()
    den = d.groupby(d["Study_id"])["_w"].sum()
    Pp = num.div(den, axis=0)
    L = pd.DataFrame(labels, columns=list(range(1, 11)))
    L["Study_id"] = sid
    Ls = L.groupby("Study_id", sort=True).max()
    idx = Ls.index.intersection(Pp.index)
    return Ls.loc[idx].to_numpy(), Pp.loc[idx][COLS].to_numpy(float), idx


def sc(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def main() -> None:
    sub, labels, lat, P = load_all()
    sid = sub.Study_id.values
    subj = sub.groupby("Study_id")["Subject_id"].first()
    pw_members = [(PW_TAG, 1 / 6)] + BASE[1:]
    Ya, Pa, idx = agg(labels, fuse(P, BASE), sid, lat)
    Yb, Pb, _ = agg(labels, fuse(P, pw_members), sid, lat)
    pats = subj.loc[idx].to_numpy()
    uniq = np.unique(pats)
    print(f"\n  fold 5: {len(idx)} study / {len(uniq)} 患者")

    a0, q0, c0 = sc(Ya, Pa)
    a1, q1, c1 = sc(Yb, Pb)
    print(f"  对照（纯 BCE）  宏AUC {a0:.4f} 宏AP {q0:.4f} 复合 {c0:.4f}")
    print(f"  稀有类加权      宏AUC {a1:.4f} 宏AP {q1:.4f} 复合 {c1:.4f}")
    print(f"  Δ = {c1-c0:+.6f}")

    print("\n  === 逐类 AP（重点看稀有类）")
    print("    %-4s %-6s %-9s %-9s %s" % ("类", "阳性", "BEC", "pw0.5", "Δ"))
    per = {}
    for c in range(9):
        x, y = ap(Ya[:, c], Pa[:, c]), ap(Yb[:, c], Pb[:, c])
        per[f"c{c+1}"] = {"pos": int(Ya[:, c].sum()), "bce": float(x),
                          "pw": float(y), "delta": float(y - x)}
        mark = "  ←" if c in (0, 2) else ""
        print("    c%-3d %-6d %-9.3f %-9.3f %+.4f%s" % (c + 1, int(Ya[:, c].sum()), x, y, y - x, mark))

    rng = np.random.default_rng(20261203)
    pos = {p: np.where(pats == p)[0] for p in uniq}
    ds = []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pos[p] for p in pick])
        ds.append(sc(Yb[rows], Pb[rows])[2] - sc(Ya[rows], Pa[rows])[2])
    ds = np.array(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print("\n  === 患者配对 bootstrap（2,000 次）")
    print("    Δ 均值 %+.6f  95%% 区间 [%+.6f, %+.6f]  P(Δ>0) = %.1f%%"
          % (ds.mean(), lo, hi, (ds > 0).mean() * 100))
    print(f"    fold 5 的配对 MDE ≈ 0.0027 ⇒ "
          f"{'✅ 超过 MDE' if abs(c1-c0) > 0.0027 else '⚠️ 未超过 MDE'}")

    json.dump({"baseline": [a0, q0, c0], "pw05": [a1, q1, c1], "delta": c1 - c0,
               "ci95": [float(lo), float(hi)], "p_gt0": float((ds > 0).mean()),
               "per_class": per, "mde": 0.0027},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
