"""搭 fold 5 尺子，并用它判定所有"以前测不动的后处理问题"。

为什么需要这个
--------------
我们现有评估集只有 **443 患者**，配对 MDE ≈ **0.0097** ⇒ 连 +0.0072 都判不实（区间下沿贴 0）。
fold 5 有 **5,771 患者**（13.0×）⇒ MDE ≈ **0.0027**（√13 = 3.61 倍改善）。

用的成员（全部折诚实，训练时没见过 fold 5）
------------------------------------------
| 槽位 | 权重 | 成员 |
|---|---|---|
| Tiny@448 s42 | 1/6 | `runs/fh_tiny448_s42`（今晚训） |
| Tiny@448 s43 | 1/6 | `runs/fh_tiny448_s43`（今晚训） |
| Tiny@512 s42 | 1/6 | **`runs/guosai_ctl42`（已有，已验证 22/23 项与部署配方相同）** |
| B3@384 s42 | 1/2 | `runs/fh_b3_384_s42`（今晚训） |

限制（必须写进结论）
------------------
这套模型训于**旧数据 30,344 图**，交付模型训于 43,445 图
⇒ 它测的是「**方向**」，不是「**幅度**」。

本脚本做四件事
------------
1. 在 fold 5 上推理 4 个成员（逐图概率，缓存）
2. 按部署口径融合（half_power，3 Tiny 各 1/6 + B3 1/2），算基线主指标
3. **侧位权重 6 档扫描** + 患者级配对 bootstrap ⇒ 第一次能判 +0.003
4. **Gate 重拟合**（支持加权 F1，类 1-9）

    python tools/build_fold5_ruler.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
CACHE = os.path.join(ROOT, "cache_merged512", "train_512.npy")
CACHE_JSON = os.path.join(ROOT, "cache_merged512", "train_512.json")
FOLDS = os.path.join(ROOT, "merged", "folds_merged.csv")
TRAIN = os.path.join(ROOT, "merged", "train.csv")
PROBS = os.path.join(RUNS, "fold5_probs")
OUT = os.path.join(ROOT, "reports", "fold5尺子.json")
COLS = [f"p{k}" for k in range(1, 11)]
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")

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


def load_spec_member(ckpt, img_size):
    """用部署侧的 deploy 模块构造成员（与包内推理一致）。"""
    from cxr.deploy import EnsemblePredictor
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16",
            "members": [{"name": os.path.basename(ckpt), "ckpt": ckpt,
                         "img_size": img_size, "cache_size": 512,
                         "norm": "per_image", "tta": False, "weight": 1.0}]}
    tmp = os.path.join(RUNS, f"_tmp_fold5_{os.path.basename(ckpt)}.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    p = EnsemblePredictor(tmp, device="cuda")
    try:
        os.remove(tmp)
    except OSError:
        pass
    return p.models[0]["model"]


def infer_fold5():
    meta = json.load(open(CACHE_JSON, encoding="utf-8"))
    dcm = meta["dicom_ids"]
    pos = {d: i for i, d in enumerate(dcm)}

    tr = pd.read_csv(TRAIN, dtype=str)
    fo = pd.read_csv(FOLDS, dtype=str)
    f5 = set(fo.loc[fo["fold"].astype(str) == "5", "Study_id"])
    sub = tr[tr.Study_id.isin(f5)].reset_index(drop=True)
    idx = np.array([pos[d] for d in sub.Dicom_id.values])
    print(f"  fold 5: {len(sub)} 图 / {sub.Study_id.nunique()} study / "
          f"{sub.Subject_id.nunique()} 患者")

    os.makedirs(PROBS, exist_ok=True)
    arr = np.load(CACHE, mmap_mode="r")
    probs = {}
    for tag, ck, sz, _w in MEMBERS:
        fp = os.path.join(PROBS, f"{tag}.npy")
        if os.path.exists(fp):
            probs[tag] = np.load(fp)
            print(f"    [cache] {tag}")
            continue
        if not os.path.exists(ck):
            raise SystemExit(f"缺成员权重: {ck}（训练还没完成？）")
        model = load_spec_member(ck, sz)
        out = np.zeros((len(idx), 10), dtype=np.float64)
        t0 = time.time()
        B = 32
        for i0 in range(0, len(idx), B):
            sl = idx[i0:i0 + B]
            x = torch.from_numpy(np.ascontiguousarray(arr[sl])).float()[:, None] / 255.0
            x = torch.nn.functional.interpolate(
                x, size=(sz, sz), mode="bilinear", align_corners=False, antialias=True)
            x = x.repeat(1, 3, 1, 1).cuda()
            m = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
            s = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
            x = (x - m) / s
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                lg = model(x)
            if isinstance(lg, (tuple, list)):
                lg = lg[0]
            out[i0:i0 + len(sl)] = torch.sigmoid(lg.float()).cpu().numpy()
        np.save(fp, out)
        probs[tag] = out
        print(f"    [done ] {tag}  {out.shape}  {time.time()-t0:.1f}s")
        del model
        torch.cuda.empty_cache()

    labels = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                labels[i, int(x) - 1] = 1
    lat = np.array([str(v or "").strip().upper().replace(" ", "") in LAT
                    for v in sub.ViewPosition.values])
    return (sub, labels, lat, probs)


def fuse(probs, lat_w):
    """部署口径：3 Tiny 各 1/6 + B3 1/2，half_power。"""
    acc = sq = None
    ws = 0.0
    for tag, _ck, _sz, w in MEMBERS:
        p = probs[tag]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def agg_study(df_labels, prob, study_ids, lat, lat_w):
    w = np.where(lat, lat_w, 1.0)
    d = pd.DataFrame(prob, columns=COLS)
    d["Study_id"] = study_ids
    d["_w"] = w
    num = d[COLS].mul(d["_w"], axis=0).groupby(d["Study_id"]).sum()
    den = d.groupby("Study_id")["_w"].sum()
    P = num.div(den, axis=0)
    L = pd.DataFrame(df_labels, columns=list(range(1, 11)))
    L["Study_id"] = study_ids
    Ls = L.groupby("Study_id", sort=True).max()
    idx = Ls.index.intersection(P.index)
    return Ls.loc[idx].to_numpy(), P.loc[idx][COLS].to_numpy(float), idx


def score(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def main() -> None:
    print("  === 1) fold 5 推理（4 个折诚实成员）")
    sub, labels, lat, probs = infer_fold5()
    sid = sub.Study_id.values
    subj = sub.groupby("Study_id")["Subject_id"].first()

    print("\n  === 2) 基线（侧位等权 = 部署口径）")
    fused = fuse(probs, 1.0)
    Y, P, idx = agg_study(labels, fused, sid, lat, 1.0)
    a, q, c = score(Y, P)
    print(f"    fold 5 基线: {len(idx)} study / {subj.loc[idx].nunique()} 患者")
    print(f"      宏AUC {a:.4f}  宏AP {q:.4f}  复合 {c:.4f}")

    print("\n  === 3) 侧位权重 6 档扫描（fold 5，5,771 患者）")
    print("    %-8s %-10s %-10s %-10s %s" % ("权重", "宏AUC", "宏AP", "复合", "Δ vs 等权"))
    res = {}
    for lw in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        Ya, Pa, _ = agg_study(labels, fused, sid, lat, lw)
        aa, qq, cc = score(Ya, Pa)
        res[str(lw)] = {"auc": aa, "ap": qq, "main": cc}
        print("    %-8.2f %-10.4f %-10.4f %-10.4f %+.6f" % (lw, aa, qq, cc, cc - c))
    best = max(res.items(), key=lambda kv: kv[1]["main"])
    print(f"    ⇒ fold 5 上的最优权重 = {best[0]}（复合 {best[1]['main']:.6f}）")
    print(f"    ⇒ 而缓存概率扫描（443 患者）给的是 0.2 —— 对得上吗？")

    print("\n  === 4) 0.2 vs 1.0 的患者配对 bootstrap（fold 5）")
    Yw, Pw, _ = agg_study(labels, fused, sid, lat, 0.2)
    pats = subj.loc[idx].to_numpy()
    uniq = np.unique(pats)
    pos = {p: np.where(pats == p)[0] for p in uniq}
    rng = np.random.default_rng(20261203)
    ds = []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pos[p] for p in pick])
        ds.append(score(Yw[rows], Pw[rows])[2] - score(Y[rows], P[rows])[2])
    ds = np.array(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print(f"    Δ 均值 {ds.mean():+.6f}  95% 区间 [{lo:+.6f}, {hi:+.6f}]  "
          f"P(Δ>0) = {(ds > 0).mean()*100:.1f}%")
    print(f"    {'✅ 区间下界 > 0 —— 第一次判定成立' if lo > 0 else '⚠️ 仍跨 0'}")

    json.dump({"n_study": int(len(idx)), "n_patient": int(len(uniq)),
               "baseline": res["1.0"], "sweep": res, "best_lw": best[0],
               "delta_02_vs_10": {"mean": float(ds.mean()),
                                  "ci95": [float(lo), float(hi)],
                                  "p_gt0": float((ds > 0).mean())},
               "note": "折诚实成员训于旧 30,344 图 ⇒ 测方向不测幅度"},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
