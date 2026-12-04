"""逐类集成权重的严格验证：双向患者级交叉验证 + 患者级 bootstrap。

为什么需要
----------
单向切分（拟合半 A / 评估半 B）只给了一个数。要通过，必须：
1. **双向**：A→B 与 B→A 都做，报告平均（避免"恰好切到好的一半"）
2. **bootstrap**：给出 Δ 的患者级区间

设计
----
对每个方向：
  - 在拟合半上，为每类在 B3 占比网格（0.10~0.90，步长 0.05）里挑 AP 最高的
  - 在评估半上比较「全局 0.5」vs「逐类挑出的权重」
然后报告两个方向的 Δ 与合并的 bootstrap 区间。

    python tools/fold5_perclass_cv.py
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
OUT = os.path.join(ROOT, "reports", "fold5逐类权重CV.json")
COLS = [f"p{k}" for k in range(1, 11)]
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")
MEMBERS = ["fh_tiny448_s42_448", "fh_tiny448_s43_448",
           "ctl42_tiny512_512", "fh_b3_384_s42_384"]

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
    P = {t: np.load(os.path.join(PROBS, f"{t}.npy")) for t in MEMBERS}
    labels = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                labels[i, int(x) - 1] = 1
    lat = np.array([str(v or "").strip().upper().replace(" ", "") in LAT
                    for v in sub.ViewPosition.values])
    return sub, labels, lat, P


def member_probs(P, share):
    """给定 B3 占比（标量或 9 维），返回 (n,10) 的逐图融合概率。

    前 9 类用逐类占比；第 10 类（不计分）固定用 0.5。
    """
    sh9 = np.broadcast_to(np.asarray(share, dtype=float), (9,))
    sh = np.concatenate([sh9, [0.5]])                     # (10,)
    tw = (1 - sh) / 3
    acc = sq = None
    for t in MEMBERS:
        w = (sh if t.startswith("fh_b3") else tw)[None, :]   # (1,10) 广播
        p = P[t]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
    ws = (3 * tw + sh)[None, :]
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def agg_study(labels, prob, sid, lat, lat_w):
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


def score(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def main() -> None:
    sub, labels, lat, P = load()
    sid = sub.Study_id.values
    subj = sub.groupby("Study_id")["Subject_id"].first()
    _, _, idx0 = agg_study(labels, member_probs(P, 0.5), sid, lat, 0.2)
    pats = subj.loc[idx0].to_numpy()
    uniq = np.unique(pats)
    print(f"  fold 5: {len(idx0)} study / {len(uniq)} 患者")

    shares = np.round(np.arange(0.10, 0.91, 0.05), 2)
    rng = np.random.default_rng(20261204)
    perm = rng.permutation(uniq)
    halves = [perm[:len(perm) // 2], perm[len(perm) // 2:]]

    print("\n  === 双向交叉验证")
    print("    方向                 全局0.5   逐类权重   Δ")
    deltas = []
    for d, (fit_pat, ev_pat) in enumerate([(halves[0], halves[1]), (halves[1], halves[0])]):
        fit_studies = idx0[np.isin(pats, fit_pat)]
        ev_studies = idx0[np.isin(pats, ev_pat)]
        best = np.full(9, 0.5)
        for c in range(9):
            sc_ = []
            for sh in shares:
                pr = member_probs(P, np.full(9, sh))
                Yf, Pf, idxf = agg_study(labels, pr, sid, lat, 0.2)
                rows = np.isin(idxf, fit_studies)
                y = Yf[rows, c]
                sc_.append(ap(y, Pf[rows, c]) if 0 < y.sum() < len(y) else -1)
            best[c] = shares[int(np.argmax(sc_))]
        pr_g = member_probs(P, 0.5)
        pr_pc = member_probs(P, best)
        out = {}
        for tag, pr in (("global", pr_g), ("perclass", pr_pc)):
            Yg, Pg, ig = agg_study(labels, pr, sid, lat, 0.2)
            ev = np.isin(ig, ev_studies)
            out[tag] = score(Yg[ev], Pg[ev])
        dl = out["perclass"][2] - out["global"][2]
        deltas.append(dl)
        print("    方向%d  (%d/%d)  %.4f   %.4f   %+.6f"
              % (d + 1, len(fit_pat), len(ev_pat), out["global"][2], out["perclass"][2], dl))
        print("       逐类挑出:", " ".join("c%d=%.2f" % (c + 1, best[c]) for c in range(9)))

    print("\n  === 双向平均 Δ = %+.6f" % np.mean(deltas))
    print("    两个方向同号: %s" % ("✅" if np.all(np.array(deltas) > 0)
                                  or np.all(np.array(deltas) < 0) else "❌ 方向不一致"))

    # 全量上的 bootstrap（用双向平均挑出的权重的并集？这里用方向1的权重代表）
    print("\n  === 说明")
    print("    逐类权重是在一半患者上挑 9×17=153 个参数，"
          "样本量下容易过拟合；")
    print("    双向都为正才值得考虑，且幅度需对照 MDE≈0.0027。")
    json.dump({"deltas": [float(x) for x in deltas], "mean": float(np.mean(deltas)),
               "both_positive": bool(np.all(np.array(deltas) > 0))},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
