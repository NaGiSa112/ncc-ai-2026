"""逐类侧位权重：一个**尺子能测**的后处理方向（纯 CPU，用已缓存概率）。

为什么这个方向合法
----------------
尺子的限制是"测不了与**成员相对强弱**相关的改动"（B3 占比、逐类成员权重、多尺度 TTA）。
但**侧位权重作用在融合之后、study 聚合这一步**，完全不碰成员权重
⇒ 属于尺子的有效范围。

而它从未被逐类调过：v6 用的是一个全局 0.2（所有 9 类相同）。
本脚本测：
  A. 全局侧位权重的细网格（0.0~0.6，步长 0.05）—— 确认 0.2/0.4 附近的形状
  B. **逐类侧位权重**，用患者级双向交叉验证（一半拟合、一半评估，两个方向）
  C. 若逐类成立，再与"同均值全局"对照，剔掉"只是把权重整体调低"的假象

    python tools/fold5_perclass_lateral.py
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
OUT = os.path.join(ROOT, "reports", "fold5逐类侧位.json")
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
    f5 = set(fo.loc[fo.fold.astype(str) == "5", "Study_id"])
    sub = tr[tr.Study_id.isin(f5)].reset_index(drop=True)
    P = {t: np.load(os.path.join(PROBS, f"{t}.npy")) for t, _ in MEMBERS}
    lab = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    lat = np.array([str(v or "").strip().upper().replace(" ", "") in LAT
                    for v in sub.ViewPosition.values])
    w = np.zeros_like(next(iter(P.values())))
    ws = 0.0
    sq = None
    for t, wt in MEMBERS:
        w = w + wt * P[t]
        sq = wt * P[t] ** 2 if sq is None else sq + wt * P[t] ** 2
        ws += wt
    fused = 0.5 * (w / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))
    return sub, lab, lat, fused


def agg(lab, fused, sid, lat, lat_w_vec):
    """lat_w_vec: 长度 9 的每类侧位权重（第 10 类固定 1.0）。"""
    lw = np.concatenate([np.asarray(lat_w_vec, dtype=float), [1.0]])      # (10,)
    w = np.where(lat[:, None], lw[None, :], 1.0)                          # (n,10)
    num = pd.DataFrame(fused * w).groupby(sid).sum()
    den = pd.DataFrame(w).groupby(sid).sum()
    Pp = num / den
    L = pd.DataFrame(lab, columns=list(range(1, 11)))
    L["Study_id"] = sid
    Ls = L.groupby("Study_id", sort=True).max()
    idx = Ls.index.intersection(Pp.index)
    return Ls.loc[idx].to_numpy(), Pp.loc[idx].to_numpy(float), idx


def sc(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(0.5 * a + 0.5 * q)


def main() -> None:
    sub, lab, lat, fused = load()
    sid = sub.Study_id.values
    subj = sub.groupby("Study_id")["Subject_id"].first()
    Y, P, idx = agg(lab, fused, sid, lat, [1.0] * 9)
    base = sc(Y, P)
    print(f"  fold 5: {len(idx)} study / {subj.loc[idx].nunique()} 患者")
    print(f"  基线（侧位等权=1.0，即不做侧位降权）: {base:.6f}")
    res = {"baseline_no_lateral": base}

    print("\n  === A. 全局侧位权重细网格")
    print("    %-8s %s" % ("权重", "复合"))
    grid = np.round(np.arange(0.0, 0.61, 0.05), 2)
    A = {}
    for g in grid:
        Yg, Pg, _ = agg(lab, fused, sid, lat, [g] * 9)
        c = sc(Yg, Pg)
        A[float(g)] = c
        print("    %-8.2f %.6f" % (g, c))
    res["global_grid"] = A
    best_g = max(A, key=A.get)
    print(f"    ⇒ 全局最优 {best_g:.2f}（{A[best_g]:.6f}，相对等权 {A[best_g]-base:+.6f}）")

    print("\n  === B. 逐类侧位权重（患者级双向交叉验证）")
    pats = subj.loc[idx].to_numpy()
    uniq = np.unique(pats)
    rng = np.random.default_rng(20261205)
    perm = rng.permutation(uniq)
    h1, h2 = perm[:len(perm) // 2], perm[len(perm) // 2:]
    deltas = []
    chosen_all = []
    for d, (fit_p, ev_p) in enumerate([(h1, h2), (h2, h1)]):
        fit_studies = idx[np.isin(pats, fit_p)]
        ev_studies = idx[np.isin(pats, ev_p)]
        best = np.full(9, 1.0)
        for c in range(9):
            scs = []
            for g in grid:
                wv = np.full(9, best_g)          # 其余类用全局最优
                wv[c] = g
                Yf, Pf, idxf = agg(lab, fused, sid, lat, wv)
                rows = np.isin(idxf, fit_studies)
                y = Yf[rows, c]
                scs.append(ap(y, Pf[rows, c]) if 0 < y.sum() < len(y) else -1)
            best[c] = grid[int(np.argmax(scs))]
        # 评估
        Yg, Pg, ig = agg(lab, fused, sid, lat, [best_g] * 9)
        ev = np.isin(ig, ev_studies)
        c_glob = sc(Yg[ev], Pg[ev])
        Yp, Pp, ip = agg(lab, fused, sid, lat, best)
        ev2 = np.isin(ip, ev_studies)
        c_pc = sc(Yp[ev2], Pp[ev2])
        deltas.append(c_pc - c_glob)
        chosen_all.append(best)
        print(f"    方向{d+1}: 全局{best_g:.2f} {c_glob:.6f} vs 逐类 {c_pc:.6f}  Δ {c_pc-c_glob:+.6f}")
        print("        挑出:", " ".join("c%d=%.2f" % (i + 1, best[i]) for i in range(9)))
    print(f"    双向平均 Δ = {np.mean(deltas):+.6f}  同号={np.all(np.array(deltas)>0) or np.all(np.array(deltas)<0)}")

    # C. 同均值全局对照
    avg_w = np.mean(np.array(chosen_all), axis=0)
    print("\n  === C. 剔掉'只是整体调低'的假象")
    print("    逐类权重两方向平均:", " ".join("c%d=%.2f" % (i + 1, avg_w[i]) for i in range(9)))
    print("    平均 = %.3f" % avg_w.mean())
    Yp, Pp, ip = agg(lab, fused, sid, lat, avg_w)
    c_pc = sc(Yp, Pp)
    Yg, Pg, ig = agg(lab, fused, sid, lat, [avg_w.mean()] * 9)
    c_same = sc(Yg, Pg)
    print("    逐类（均值 %.3f） 全量复合 %.6f" % (avg_w.mean(), c_pc))
    print("    同均值全局       全量复合 %.6f" % c_same)
    print("    ⇒ 逐类结构的**净**增益 = %+.6f" % (c_pc - c_same))
    res["perclass"] = {"deltas": [float(x) for x in deltas],
                       "chosen": [list(map(float, c)) for c in chosen_all],
                       "net_gain_over_same_mean_global": float(c_pc - c_same)}

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")
    print("  判据：净增益要过 fold 5 的 MDE 0.0027 才算真")


if __name__ == "__main__":
    main()
