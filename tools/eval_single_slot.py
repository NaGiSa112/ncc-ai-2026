"""通用的「v5 单槽替换」评估：换掉一只 Tiny，走同一正式入口，做患者配对 bootstrap。

用法
----
    python tools/eval_single_slot.py <新checkpoint路径> <结果标签>

例：
    python tools/eval_single_slot.py runs/grid_asl/last.pt asl
    python tools/eval_single_slot.py runs/grid_scale90/last.pt scale90

设计（沿用评审 R2 第 3-4 步）
---------------------------
- 复制 v5 包 → 只替换 `model/tiny448_s42_merged.pt`
- 其余三只权重、half_power、等权 study 聚合、Gate 0.225 全部不动
- 走**包内自己的正式入口**跑旧 859 / 新 700
- 按 Study_id 对齐，报九类宏 AUC / 宏 AP / 主指标 / Δ
- 患者整簇配对 bootstrap 2,000 次
- 单列 c1/c4/c8 的 AP（这三类是我们的弱项）
- 判定：两集均正且区间下界>0 → 部署；点估计正但跨 0 → 待复核；无增益 → 保留原 Tiny
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
V5 = os.path.join(ROOT, "国赛", "提交材料_v5", "提交材料")
OUTDIR = os.path.join(ROOT, "runs")
PY = sys.executable
COLS = [f"p{k}" for k in range(1, 11)]
SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]
A_DIRS = [os.path.join("entry_t4z5z9wp", "out_old_valid"),
          os.path.join("entry_t4z5z9wp", "out_new_valid")]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def labels(root):
    d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
    lab = np.zeros((len(d), 10), dtype=int)
    for i, s in enumerate(d.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    o = pd.DataFrame(lab, columns=list(range(1, 11)))
    o["Study_id"] = d.Study_id.values
    return o.groupby("Study_id", sort=True).max()


def subj_map(root):
    d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
    return d.groupby("Study_id")["Subject_id"].first()


def load_wide(d, root):
    f = os.path.join(OUTDIR, d, "submission.csv")
    t = pd.read_csv(f, dtype={"Study_id": str})
    w = t.pivot_table(index="Study_id", columns="Predict_class",
                      values="Probability", aggfunc="first").reindex(columns=list(range(1, 11)))
    lab = labels(root)
    idx = lab.index.intersection(w.index)
    return lab.loc[idx], w.loc[idx].to_numpy(float), idx


def score(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("用法: eval_single_slot.py <ckpt> <tag>")
    ck, tag = sys.argv[1], sys.argv[2]
    if not os.path.isabs(ck):
        ck = os.path.join(ROOT, ck)
    if not os.path.exists(ck):
        raise SystemExit(f"缺 checkpoint: {ck}")

    exp = os.path.join(ROOT, "国赛", f"提交材料_SS{tag}", "提交材料")
    if os.path.exists(exp):
        shutil.rmtree(exp)
    shutil.copytree(V5, exp)
    tgt = os.path.join(exp, "model", "tiny448_s42_merged.pt")
    shutil.copy2(ck, tgt)
    print(f"  ✅ 复制 v5 → 实验包，替换 {os.path.basename(tgt)}")
    print(f"     新权重: {os.path.relpath(ck, ROOT)}")
    print(f"     其余三只权重、half_power、等权聚合、Gate 0.225 全部沿用 v5")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, ".pylibs")
    env["PYTHONIOENCODING"] = "utf-8"
    env["CXR_GUOSAI_MODEL_DIR"] = os.path.join(exp, "model")
    for setname, root in SETS:
        out = os.path.join(OUTDIR, f"entry_SS{tag}_{setname}")
        log = os.path.join(OUTDIR, f"entry_SS{tag}_{setname}.log")
        print(f"  ▶ 入口 → {setname}")
        with open(log, "w", encoding="utf-8") as lf:
            p = subprocess.run([PY, "-u", os.path.join(exp, "code", "predict_and_cost.py"),
                                "--data_root", root,
                                "--meta", os.path.join(root, "valid.csv"),
                                "--out_dir", out], env=env, stdout=lf, stderr=subprocess.STDOUT)
        ok = p.returncode == 0 and os.path.exists(os.path.join(out, "submission.csv"))
        print(f"    {'✅' if ok else '❌'} rc={p.returncode}")
        if not ok:
            raise SystemExit(1)

    Ys, Pa, Pb, sj = [], [], [], []
    print("\n  === 逐集")
    print("  %-10s %-6s %-11s %-11s %s" % ("集", "n", "A(v5)", "B(换槽)", "B−A"))
    for (setname, root), a_dir in zip(SETS, A_DIRS):
        Ya, PA, ia = load_wide(a_dir, root)
        Yb, PB, ib = load_wide(os.path.join(f"entry_SS{tag}_{setname}"), root)
        idx = ia.intersection(ib)
        Y = ((Ya.loc[idx] + Yb.loc[idx]) > 0).astype(int).to_numpy()
        a = pd.DataFrame(PA, index=ia, columns=COLS).loc[idx].to_numpy(float)
        b = pd.DataFrame(PB, index=ib, columns=COLS).loc[idx].to_numpy(float)
        ca, cb = score(Y, a)[2], score(Y, b)[2]
        print("  %-10s %-6d %-11.6f %-11.6f %+.6f" % (setname, len(idx), ca, cb, cb - ca))
        Ys.append(Y)
        Pa.append(a)
        Pb.append(b)
        sj.append(subj_map(root).loc[idx])

    Y = np.vstack(Ys)
    PA = np.vstack(Pa)
    PB = np.vstack(Pb)
    subs = pd.concat(sj)
    a0, q0, c0 = score(Y, PA)
    a1, q1, c1 = score(Y, PB)
    d0 = c1 - c0
    print("\n  === 合并")
    print("    A (v5)     宏AUC %.6f  宏AP %.6f  主指标 %.6f" % (a0, q0, c0))
    print("    B (换槽)   宏AUC %.6f  宏AP %.6f  主指标 %.6f" % (a1, q1, c1))
    print("    Δ = %+.6f" % d0)

    print("\n  === c1/c4/c8（弱类）")
    print("    %-4s %-6s %-9s %-9s %s" % ("类", "阳性", "A AP", "B AP", "B−A"))
    per = {}
    for c in (0, 3, 7):
        x, y = ap(Y[:, c], PA[:, c]), ap(Y[:, c], PB[:, c])
        per[f"c{c+1}"] = {"pos": int(Y[:, c].sum()), "a": float(x), "b": float(y), "d": float(y - x)}
        print("    c%-3d %-6d %-9.4f %-9.4f %+.4f" % (c + 1, int(Y[:, c].sum()), x, y, y - x))

    rng = np.random.default_rng(20261203)
    pats = subs.to_numpy()
    uniq = np.unique(pats)
    pos = {p: np.where(pats == p)[0] for p in uniq}
    ds = []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pos[p] for p in pick])
        ds.append(score(Y[rows], PB[rows])[2] - score(Y[rows], PA[rows])[2])
    ds = np.array(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print("\n  === 患者整簇配对 bootstrap（2,000 次）")
    print("    Δ 均值 %+.6f   95%% 区间 [%+.6f, %+.6f]   P(Δ>0) = %.1f%%"
          % (ds.mean(), lo, hi, (ds > 0).mean() * 100))
    verdict = ("✅ 部署（区间下界>0）" if lo > 0 else
               "⚠️ 待复核（点估计正但跨 0）" if d0 > 0 else "❌ 保留原 Tiny")
    print(f"\n  === 判定\n    {verdict}")
    json.dump({"tag": tag, "ckpt": os.path.relpath(ck, ROOT),
               "A": [a0, q0, c0], "B": [a1, q1, c1], "delta": d0,
               "ci95": [float(lo), float(hi)], "p_gt0": float((ds > 0).mean()),
               "per_class": per, "verdict": verdict},
              open(os.path.join(ROOT, "reports", f"单槽_{tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
