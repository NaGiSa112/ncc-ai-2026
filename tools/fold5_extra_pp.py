"""两项未试过的后处理在 fold 5 尺子上的测试（零训练，纯推理/纯后处理）。

设计原则：只测**融合之后**的操作（尺子的有效范围），且**只用 fold 5 的既有逐图概率**。

A. 类 10 一致性
   类 10 = "无异常"，是类 1-9 的补集。它不参与评分，但**它的预测携带
   "这张片子正常"的信息**，可以用来重排类 1-9。从未试过。
   变体：
     - a1: p'(c) = p(c) · (1 − p10)                    线性抑制
     - a2: p'(c) = p(c) · (1 − p10)^0.5                弱抑制
     - a3: p'(c) = p(c) · (1 − p10)^2                  强抑制
     - a4: 行归一化 p'(c) = p(c) / Σ_{1..9} p          纯跨类重标定
     - a5: a1 之后再行归一化

B. 多尺度 TTA
   历史上只试过 448 单尺度 + 翻转 TTA（为负）。**跨尺度平均从未试过**。
   做法：每只成员在它自己的训练分辨率 + 一个邻近分辨率各推理一次，概率平均。
   注意这需要重新推理，本脚本会做（4 成员 × 2 尺度 ≈ 6 分钟）。

    python tools/fold5_extra_pp.py [a|b|all]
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
OUT = os.path.join(ROOT, "reports", "fold5额外后处理.json")
COLS = [f"p{k}" for k in range(1, 11)]
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")

# (tag, ckpt, 训练分辨率, 权重)
MEMBERS = [
    ("fh_tiny448_s42", os.path.join(RUNS, "fh_tiny448_s42", "last.pt"), 448, 1 / 6),
    ("fh_tiny448_s43", os.path.join(RUNS, "fh_tiny448_s43", "last.pt"), 448, 1 / 6),
    ("ctl42_tiny512", os.path.join(RUNS, "guosai_ctl42", "last.pt"), 512, 1 / 6),
    ("fh_b3_384_s42", os.path.join(RUNS, "fh_b3_384_s42", "last.pt"), 384, 0.5),
]

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def fold5_meta():
    tr = pd.read_csv(TRAIN, dtype=str)
    fo = pd.read_csv(FOLDS, dtype=str)
    f5 = set(fo.loc[fo.fold.astype(str) == "5", "Study_id"])
    sub = tr[tr.Study_id.isin(f5)].reset_index(drop=True)
    lab = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    lat = np.array([str(v or "").strip().upper().replace(" ", "") in LAT
                    for v in sub.ViewPosition.values])
    return sub, lab, lat


def agg(lab, prob, sid, lat, lat_w=0.2):
    w = np.where(lat, lat_w, 1.0)
    d = pd.DataFrame(prob, columns=COLS)
    d["Study_id"] = sid
    d["_w"] = w
    num = d[COLS].mul(d["_w"], axis=0).groupby(d["Study_id"]).sum()
    den = d.groupby("Study_id")["_w"].sum()
    Pp = num.div(den, axis=0)
    L = pd.DataFrame(lab, columns=list(range(1, 11)))
    L["Study_id"] = sid
    Ls = L.groupby("Study_id", sort=True).max()
    idx = Ls.index.intersection(Pp.index)
    return Ls.loc[idx].to_numpy(), Pp.loc[idx][COLS].to_numpy(float), idx


def sc(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def fuse(probs, weights=None):
    ws = 0.0
    acc = sq = None
    for (tag, _c, _s, w0) in MEMBERS:
        w = (weights or {}).get(tag, w0)
        p = probs[tag]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def infer_at(tag, ckpt, size, sub):
    """在指定分辨率上推理 fold 5（缓存）。"""
    fp = os.path.join(PROBS, f"{tag}_{size}.npy")
    if os.path.exists(fp):
        return np.load(fp)
    from cxr.deploy import EnsemblePredictor
    from cxr.infer import preprocess
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16",
            "members": [{"name": tag, "ckpt": ckpt, "img_size": size,
                         "cache_size": 512, "norm": "per_image", "tta": False, "weight": 1.0}]}
    tmp = os.path.join(RUNS, "_tmp_extra.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"))
    pred = EnsemblePredictor(tmp, device="cuda")
    model = pred.models[0]["model"]
    meta = json.load(open(CACHE_JSON, encoding="utf-8"))
    pos = {d: i for i, d in enumerate(meta["dicom_ids"])}
    idx = np.array([pos[d] for d in sub.Dicom_id.values])
    arr = np.load(CACHE, mmap_mode="r")
    out = np.zeros((len(idx), 10), dtype=np.float64)
    t0 = time.time()
    for i0 in range(0, len(idx), 32):
        sl = idx[i0:i0 + 32]
        x = torch.stack([preprocess(np.ascontiguousarray(arr[j]), size, "per_image")
                         for j in sl]).cuda().float()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            lg = model(x)
        if isinstance(lg, (tuple, list)):
            lg = lg[0]
        out[i0:i0 + len(sl)] = torch.sigmoid(lg.float()).cpu().numpy()
    np.save(fp, out)
    print(f"    [done ] {tag}@{size}  {time.time()-t0:.1f}s")
    del model
    torch.cuda.empty_cache()
    return out


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    sub, lab, lat = fold5_meta()
    sid = sub.Study_id.values
    base_probs = {t: np.load(os.path.join(PROBS, f"{t}_{s}.npy")) for t, _c, s, _w in MEMBERS}
    Y, P0, idx = agg(lab, fuse(base_probs), sid, lat)
    a0, q0, c0 = sc(Y, P0)
    print(f"  fold 5 基线（B3@50%, 侧位0.2）: {a0:.4f} / {q0:.4f} / {c0:.4f}")
    res = {"baseline": {"auc": a0, "ap": q0, "main": c0}}

    # ---------- A. 类 10 一致性 ----------
    if mode in ("a", "all"):
        print("\n  === A. 类 10 一致性（纯后处理，零推理）")
        p10 = P0[:, 9]
        variants = {
            "a1 线性抑制 (1-p10)": P0[:, :9] * (1 - p10)[:, None],
            "a2 弱抑制 (1-p10)^0.5": P0[:, :9] * np.power(np.clip(1 - p10, 1e-6, 1), 0.5)[:, None],
            "a3 强抑制 (1-p10)^2": P0[:, :9] * np.power(np.clip(1 - p10, 1e-6, 1), 2)[:, None],
            "a4 行归一化": P0[:, :9] / np.clip(P0[:, :9].sum(axis=1, keepdims=True), 1e-6, None),
        }
        print("    %-24s %-10s %-10s %-10s %s" % ("变体", "宏AUC", "宏AP", "复合", "Δ"))
        for name, pv in variants.items():
            Pv = np.concatenate([pv, p10[:, None]], axis=1)
            a, q, c = sc(Y, Pv)
            print("    %-24s %-10.4f %-10.4f %-10.4f %+.6f" % (name, a, q, c, c - c0))
            res.setdefault("class10", {})[name] = {"auc": a, "ap": q, "main": c, "delta": c - c0}
        # a1 + 行归一化
        pv = res["class10"]["a1 线性抑制 (1-p10)"]
        p1 = P0[:, :9] * (1 - p10)[:, None]
        pv2 = p1 / np.clip(p1.sum(axis=1, keepdims=True), 1e-6, None)
        a, q, c = sc(Y, np.concatenate([pv2, p10[:, None]], axis=1))
        print("    %-24s %-10.4f %-10.4f %-10.4f %+.6f" % ("a5 a1+行归一化", a, q, c, c - c0))
        res["class10"]["a5 a1+行归一化"] = {"auc": a, "ap": q, "main": c, "delta": c - c0}

    # ---------- B. 多尺度 TTA ----------
    if mode in ("b", "all"):
        print("\n  === B. 多尺度 TTA（每只成员多一个邻近分辨率）")
        # 邻近分辨率：448→512, 512→448, 384→448
        alt = {"fh_tiny448_s42": 512, "fh_tiny448_s43": 512,
               "ctl42_tiny512": 448, "fh_b3_384_s42": 448}
        for t, c, s, _w in MEMBERS:
            if not os.path.exists(os.path.join(PROBS, f"{t}_{alt[t]}.npy")):
                print(f"    推理 {t}@{alt[t]} …")
                infer_at(t, c, alt[t], sub)
        mix = {}
        for t, _c, s, _w in MEMBERS:
            p1 = base_probs[t]
            p2 = np.load(os.path.join(PROBS, f"{t}_{alt[t]}.npy"))
            mix[t] = 0.5 * (p1 + p2)
        Yb, Pb, _ = agg(lab, fuse(mix), sid, lat)
        a, q, c = sc(Yb, Pb)
        print("    %-24s %-10.4f %-10.4f %-10.4f %+.6f"
              % ("多尺度平均", a, q, c, c - c0))
        res["multiscale"] = {"auc": a, "ap": q, "main": c, "delta": c - c0,
                             "alt_sizes": alt}
        # 只换 B3（它是最重的成员）
        mix2 = dict(base_probs)
        mix2["fh_b3_384_s42"] = 0.5 * (base_probs["fh_b3_384_s42"]
                                       + np.load(os.path.join(PROBS, "fh_b3_384_s42_448.npy")))
        Yc, Pc, _ = agg(lab, fuse(mix2), sid, lat)
        a, q, c = sc(Yc, Pc)
        print("    %-24s %-10.4f %-10.4f %-10.4f %+.6f"
              % ("只 B3 多尺度", a, q, c, c - c0))
        res["multiscale_b3only"] = {"auc": a, "ap": q, "main": c, "delta": c - c0}

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")
    print("  参考：fold 5 的配对 MDE ≈ 0.0027 ⇒ 小于它的都判不出")


if __name__ == "__main__":
    main()
