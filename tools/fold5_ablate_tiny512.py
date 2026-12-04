"""在 fold 5 尺子（5,771 患者）上复算"去掉 tiny512"的消融 —— 纯 numpy，0 GPU 秒。

为什么必须做（评审 R1 第六轮指出）
--------------------------------
我在 443 患者尺子上测出「去掉 tiny_512s42 ⇒ Δ +0.000153，P>0=60.4%」，
然后写成「**第 4 个成员位是免费的**」。

**那是从"测不出"推出了"为零"。** 443 患者的配对 MDE 是 0.0097，
那只 Tiny 的真实贡献是 0、+0.003 还是 +0.005，那份数据一个都排除不了。

fold 5 有 5,771 患者、MDE ≈ 0.0027，而且四只尺子成员的逐图概率**已经缓存**
⇒ 重算是纯 numpy，不占 GPU。

判读标准
--------
| fold 5 上的 Δ | 结论 |
|---|---|
| \|Δ\| < 0.0027 | 在 3.6 倍分辨力下仍测不出 ⇒「位置免费」才站得住 |
| Δ > +0.0027 | 那只 Tiny 其实在帮忙 ⇒ **v7b 会掉分** |
| Δ < −0.0027 | 去掉它更好 ⇒ **这本身就是可交的改动** |

另外按 R1 的建议单独看 **c2**（431 阳性，443 患者尺子上掉了 −0.0057）。

    python tools/fold5_ablate_tiny512.py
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
OUT = os.path.join(ROOT, "reports", "fold5消融_tiny512.json")
COLS = [f"p{k}" for k in range(1, 11)]
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")

# 四只尺子成员（与 build_fold5_ruler.py 一致）
FULL = [("fh_tiny448_s42_448", 1 / 6), ("fh_tiny448_s43_448", 1 / 6),
        ("ctl42_tiny512_512", 1 / 6), ("fh_b3_384_s42_384", 0.5)]
# 去掉 ctl42（= tiny512 槽位）后，权重重归一到 2 Tiny@0.25 + B3@0.5
DROP = [("fh_tiny448_s42_448", 0.25), ("fh_tiny448_s43_448", 0.25),
        ("fh_b3_384_s42_384", 0.5)]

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
    P = {t: np.load(os.path.join(PROBS, f"{t}.npy")) for t, _ in FULL}
    lab = np.zeros((len(sub), 10), dtype=int)
    for i, s in enumerate(sub.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    lat = np.array([str(v or "").strip().upper().replace(" ", "") in LAT
                    for v in sub.ViewPosition.values])
    return sub, lab, lat, P


def fuse(P, members):
    acc = sq = None
    ws = 0.0
    for t, w in members:
        p = P[t]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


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
    return float(0.5 * a + 0.5 * q)


def main() -> None:
    sub, lab, lat, P = load()
    sid = sub.Study_id.values
    subj = sub.groupby("Study_id")["Subject_id"].first()

    Yf, Pf, idx = agg(lab, fuse(P, FULL), sid, lat)
    Yd, Pd, _ = agg(lab, fuse(P, DROP), sid, lat)
    pats = subj.loc[idx].to_numpy()
    uniq = np.unique(pats)
    print(f"  fold 5: {len(idx)} study / {len(uniq)} 患者   （MDE ≈ 0.0027）")

    cf, cd = sc(Yf, Pf), sc(Yd, Pd)
    print(f"\n  四成员（含 [tiny512 槽]）  {cf:.6f}")
    print(f"  去掉 [tiny512 槽]          {cd:.6f}")
    print(f"  Δ = {cd - cf:+.6f}   {'✅ 超过 MDE' if abs(cd - cf) > 0.0027 else '⚠️ 未超过 MDE'}")

    print("\n  === 逐类 AP（R1 要求重点看 c2）")
    print("    %-4s %-6s %-9s %-9s %s" % ("类", "阳性", "四成员", "去掉后", "Δ"))
    per = {}
    for c in range(9):
        x, y = ap(Yf[:, c], Pf[:, c]), ap(Yd[:, c], Pd[:, c])
        per[f"c{c+1}"] = {"pos": int(Yf[:, c].sum()), "full": float(x),
                          "drop": float(y), "delta": float(y - x)}
        mark = "  ← R1 要求重点看" if c == 1 else ""
        print("    c%-3d %-6d %-9.4f %-9.4f %+.4f%s"
              % (c + 1, int(Yf[:, c].sum()), x, y, y - x, mark))

    pos = {p: np.where(pats == p)[0] for p in uniq}
    rng = np.random.default_rng(20261206)
    ds = []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pos[p] for p in pick])
        ds.append(sc(Yd[rows], Pd[rows]) - sc(Yf[rows], Pf[rows]))
    ds = np.array(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print(f"\n  === 患者配对 bootstrap（2,000 次）\n    Δ {ds.mean():+.6f}  "
          f"CI [{lo:+.6f}, {hi:+.6f}]  P(Δ>0) = {(ds > 0).mean() * 100:.1f}%")

    if abs(cd - cf) < 0.0027:
        verdict = "⚠️ 仍测不出 ⇒「位置免费」仅在 MDE 意义上成立（不等于零）"
    elif cd - cf > 0:
        verdict = "❌ 那只 Tiny 其实在帮忙 ⇒ v7b 会掉分"
    else:
        verdict = "✅ 去掉更好 ⇒ 这本身就是可交的改动"
    print(f"    判定: {verdict}")

    json.dump({"n_study": int(len(idx)), "n_patient": int(len(uniq)),
               "full": cf, "drop": cd, "delta": cd - cf,
               "ci95": [float(lo), float(hi)], "p_gt0": float((ds > 0).mean()),
               "per_class": per, "verdict": verdict},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
