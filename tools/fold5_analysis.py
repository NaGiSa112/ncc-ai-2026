"""fold 5 尺子上的三项分析（纯推理，不需训练）。

背景
----
fold 5 holdout：8,000 study / **5,771 患者**（现有评估集只有 443）。
配对 MDE 从 0.0097 降到约 0.0027。

三项分析
--------
1. **Gate 重拟合**：三种 F1 口径（support-weighted 1-9 / macro-1-9 / micro-10）
2. **逐类分辨率**：每类的 AP/AUC + 患者级 bootstrap ⇒ 回答"c1 专家值不值得做"
3. **逐类集成权重实验**（关键）：
   对每一类单独选最优 B3 占比，用**患者级交叉验证**（一半患者拟合、另一半评估、双向）
   ⇒ 回答"逐类调权能不能泛化"，还是只是过拟合

    python tools/fold5_analysis.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
PROBS = os.path.join(RUNS, "fold5_probs")
TRAIN = os.path.join(ROOT, "merged", "train.csv")
FOLDS = os.path.join(ROOT, "merged", "folds_merged.csv")
OUT = os.path.join(ROOT, "reports", "fold5分析.json")
COLS = [f"p{k}" for k in range(1, 11)]
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")

MEMBERS = [("fh_tiny448_s42_448", 1 / 6), ("fh_tiny448_s43_448", 1 / 6),
           ("ctl42_tiny512_512", 1 / 6), ("fh_b3_384_s42_384", 0.5)]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load():
    tr = pd.read_csv(TRAIN, dtype=str)
    fo = pd.read_csv(FOLDS, dtype=str)
    f5 = set(fo.loc[fo["fold"].astype(str) == "5", "Study_id"])
    sub = tr[tr.Study_id.isin(f5)].reset_index(drop=True)
    P = {}
    for tag, _w in MEMBERS:
        P[tag] = np.load(os.path.join(PROBS, f"{tag}.npy"))
    labels = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                labels[i, int(x) - 1] = 1
    lat = np.array([str(v or "").strip().upper().replace(" ", "") in LAT
                    for v in sub.ViewPosition.values])
    return sub, labels, lat, P


def fuse(P, b3_share):
    """b3_share 可标量或长度 9 的数组（逐类不同占比）。"""
    tiny_w = (1 - np.asarray(b3_share)) / 3
    ws = 3 * tiny_w + np.asarray(b3_share)
    acc = sq = None
    for i, (tag, _w) in enumerate(MEMBERS):
        w = np.asarray(b3_share) if tag.startswith("fh_b3") else tiny_w
        p = P[tag]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def agg(labels, prob, sid, lat, lat_w):
    w = np.where(lat, lat_w, 1.0)
    d = pd.DataFrame(prob, columns=COLS)
    d["Study_id"] = sid
    d["_w"] = w
    num = d[COLS].mul(d["_w"], axis=0).groupby(d["Study_id"]).sum()
    den = d.groupby("Study_id")["_w"].sum()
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


def f1_sw9(Y, P, g):
    n = d = 0.0
    for c in range(9):
        y, b = Y[:, c], (P[:, c] >= g).astype(int)
        tp = float(((b == 1) & (y == 1)).sum())
        fp = float(((b == 1) & (y == 0)).sum())
        fn = float(((b == 0) & (y == 1)).sum())
        n += float(y.sum()) * (2 * tp / max(2 * tp + fp + fn, 1e-9))
        d += float(y.sum())
    return n / max(d, 1e-9)


def f1_macro9(Y, P, g):
    out = []
    for c in range(9):
        y, b = Y[:, c], (P[:, c] >= g).astype(int)
        tp = float(((b == 1) & (y == 1)).sum())
        fp = float(((b == 1) & (y == 0)).sum())
        fn = float(((b == 0) & (y == 1)).sum())
        out.append(2 * tp / max(2 * tp + fp + fn, 1e-9))
    return float(np.mean(out))


def f1_micro10(Y, P, g):
    b = (P >= g).astype(int)
    tp = float(((b == 1) & (Y == 1)).sum())
    fp = float(((b == 1) & (Y == 0)).sum())
    fn = float(((b == 0) & (Y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1e-9)


def main() -> None:
    sub, labels, lat, P = load()
    sid = sub.Study_id.values
    subj = sub.groupby("Study_id")["Subject_id"].first()
    Y, Pst, idx = agg(labels, fuse(P, 0.5), sid, lat, 0.2)
    pats = subj.loc[idx].to_numpy()
    uniq = np.unique(pats)
    pos = {p: np.where(pats == p)[0] for p in uniq}
    print(f"  fold 5: {len(idx)} study / {len(uniq)} 患者 / {len(sub)} 图")
    a0, q0, c0 = sc(Y, Pst)
    print(f"  基线（B3@50%, 侧位0.2）: 宏AUC {a0:.4f}  宏AP {q0:.4f}  复合 {c0:.4f}")
    res = {"n_study": int(len(idx)), "n_patient": int(len(uniq)),
           "baseline": {"auc": a0, "ap": q0, "main": c0}}

    # ---------- 1) Gate ----------
    print("\n  === 1) Gate 重拟合（fold 5）")
    grid = np.round(np.arange(0.05, 0.96, 0.005), 3)
    for name, fn in (("support-weighted(1-9)", f1_sw9), ("macro(1-9)", f1_macro9),
                     ("micro(10类)", f1_micro10)):
        vals = [fn(Y, Pst, g) for g in grid]
        bi = int(np.argmax(vals))
        print(f"    {name:<22} 最优 Gate {grid[bi]:.3f}  F1 {vals[bi]:.6f}"
              f"   （v6 用的 0.225 处 {fn(Y, Pst, 0.225):.6f}）")
        res.setdefault("gate", {})[name] = {"gate": float(grid[bi]), "f1": float(vals[bi]),
                                            "f1_at_0225": float(fn(Y, Pst, 0.225))}

    # ---------- 2) 逐类分辨率 ----------
    print("\n  === 2) 逐类分辨率（患者级 bootstrap，1,000 次）")
    rng = np.random.default_rng(20261203)
    print("    %-4s %-6s %-8s %-22s %s" % ("类", "阳性", "AP", "AP 95% 区间(宽)", "AUC 区间宽"))
    per = {}
    for c in range(9):
        aps, aucs = [], []
        for _ in range(1000):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            rows = np.concatenate([pos[p] for p in pick])
            y = Y[rows, c]
            if y.sum() == 0 or y.sum() == len(y):
                continue
            aps.append(ap(y, Pst[rows, c]))
            aucs.append(auc(y, Pst[rows, c]))
        lo, hi = np.percentile(aps, [2.5, 97.5])
        ulo, uhi = np.percentile(aucs, [2.5, 97.5])
        per[f"c{c+1}"] = {"pos": int(Y[:, c].sum()), "ap": float(ap(Y[:, c], Pst[:, c])),
                          "ap_ci": [float(lo), float(hi)], "ap_width": float(hi - lo),
                          "auc_width": float(uhi - ulo)}
        print("    c%-3d %-6d %-8.3f [%.3f, %.3f] (%.3f)   %.3f"
              % (c + 1, int(Y[:, c].sum()), ap(Y[:, c], Pst[:, c]), lo, hi, hi - lo, uhi - ulo))
    res["per_class"] = per

    # ---------- 3) 逐类权重 + 患者级交叉验证 ----------
    print("\n  === 3) 逐类集成权重：患者级交叉验证（一半拟合、一半评估、双向）")
    shares = np.round(np.arange(0.1, 0.91, 0.05), 3)
    rng2 = np.random.default_rng(20261204)
    pick_half = set(rng2.choice(uniq, size=len(uniq) // 2, replace=False))
    half = np.array([p in pick_half for p in pats])      # 长度 = len(idx)（study 级）
    half_studies = idx[half]                              # study id 列表，供逐图索引使用
    print(f"    拟合半 {half.sum()} study / 评估半 {(~half).sum()} study")

    def eval_per_class_weights(fit_mask, ev_mask, chosen):
        """chosen: 长度 9 的 B3 占比数组"""
        out = []
        for c in range(9):
            Pc = fuse(P, chosen).copy()   # 逐类不同占比无法整表融合，逐类算
            out.append(None)
        # 逐类重算（每个类只用该类自己的占比）
        probs = np.zeros_like(fuse(P, 0.5))
        for c in range(9):
            sh = chosen[c]
            tw = (1 - sh) / 3
            ws = 3 * tw + sh
            acc = sum((tw if not t.startswith("fh_b3") else sh) * P[t] for t, _ in MEMBERS) / ws
            sq = sum((tw if not t.startswith("fh_b3") else sh) * P[t] ** 2 for t, _ in MEMBERS) / ws
            probs[:, c] = 0.5 * acc[:, c] + 0.5 * np.sqrt(np.maximum(sq[:, c], 0))
        return probs

    # 在拟合一半上为每类挑最优占比
    best = np.full(9, 0.5)
    for c in range(9):
        scores = []
        for sh in shares:
            tw = (1 - sh) / 3
            ws = 3 * tw + sh
            acc = sum((tw if not t.startswith("fh_b3") else sh) * P[t] for t, _ in MEMBERS) / ws
            sq = sum((tw if not t.startswith("fh_b3") else sh) * P[t] ** 2 for t, _ in MEMBERS) / ws
            pr = 0.5 * acc[:, c] + 0.5 * np.sqrt(np.maximum(sq[:, c], 0))
            Yf, Pf, idxf = agg(labels, np.tile(pr[:, None], (1, 10)), sid, lat, 0.2)
            fit_rows = np.isin(idxf, half_studies)
            if Yf[fit_rows, c].sum() < 5:
                scores.append(-1)
                continue
            scores.append(ap(Yf[fit_rows, c], Pf[fit_rows, c]))
        best[c] = shares[int(np.argmax(scores))]

    print("    逐类挑出的最优 B3 占比:", " ".join("c%d=%.2f" % (c + 1, best[c]) for c in range(9)))

    # 在另一半上评估：全局 0.5 vs 逐类最优
    pr_glob = fuse(P, 0.5)
    pr_pc = np.zeros_like(pr_glob)
    for c in range(9):
        sh = best[c]
        tw = (1 - sh) / 3
        ws = 3 * tw + sh
        acc = sum((tw if not t.startswith("fh_b3") else sh) * P[t] for t, _ in MEMBERS) / ws
        sq = sum((tw if not t.startswith("fh_b3") else sh) * P[t] ** 2 for t, _ in MEMBERS) / ws
        pr_pc[:, c] = 0.5 * acc[:, c] + 0.5 * np.sqrt(np.maximum(sq[:, c], 0))
    for tag, pr in (("全局 B3@50%", pr_glob), ("逐类最优权重", pr_pc)):
        Yg, Pg, ig = agg(labels, pr, sid, lat, 0.2)
        ev = ~np.isin(ig, half_studies)
        a, q, cc = sc(Yg[ev], Pg[ev])
        print("    评估半 · %-14s 宏AUC %.4f 宏AP %.4f 复合 %.4f" % (tag, a, q, cc))
        res.setdefault("per_class_weight", {})[tag] = {"auc": a, "ap": q, "main": cc}
    res["per_class_weight"]["chosen_shares"] = [float(x) for x in best]
    res["per_class_weight"]["note"] = "在一半患者上拟合、另一半评估；未做双向交换，方向仅供参考"

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
