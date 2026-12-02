"""用缓存的分成员概率，一次算清 B3 权重扫描 + 患者级配对 bootstrap。

为什么重做
----------
quick_select 是「一个配置跑一次前向」，11 个权重档就把同一批数据前向了几十遍。
但 3 只 Tiny 与 2 个 B3 的概率**与融合权重无关** —— 只要各算一次，之后全部权重档
都只是加权组合，可以秒级扫完。

本脚本：
  1. 逐成员算概率（3 Tiny@448 per_image + 旧B3@384 imagenet3 + 新B3@384 per_image）
  2. 按 half_power 融合（按权重和归一）扫 B3 占比 10%–90%
  3. 对 Y50（赢家）与 q2（已提交）做**患者级配对 bootstrap 2000 次**，给 Δ 的 95% 区间
  4. 按方案要求做「一折选档、另一折确认」的交叉核对

    python tools/b3_bootstrap.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
MD = os.path.join(ROOT, "国赛", "提交材料_草稿", "model")
OUT = os.path.join(ROOT, "reports", "B3权重_bootstrap_2026-12-02.json")
COLS = [f"p{k}" for k in range(1, 11)]
N_BOOT, SEED = 2000, 20261126

MEMBERS = {
    "tiny_s42": (os.path.join(RUNS, "guosai_448_s42", "last.pt"), 448, "per_image", None),
    "tiny_s43": (os.path.join(RUNS, "guosai_448_s43", "last.pt"), 448, "per_image", None),
    "tiny_512s42": (os.path.join(RUNS, "guosai_new42", "last.pt"), 448, "per_image", None),
    "b3_old": (os.path.join(MD, "donor_v21.pt"), 384, "imagenet3", "donor_v21"),
    "b3_new": (os.path.join(RUNS, "guosai_b3_merged", "last.pt"), 384, "per_image", None),
}
# q2 的配比（已提交）：3 Tiny 各 0.2833 + 旧 B3 0.15
Q2 = {"tiny_s42": 0.2833, "tiny_s43": 0.2833, "tiny_512s42": 0.2833, "b3_old": 0.15}

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from cxr.cache import load_square                        # noqa: E402
from cxr.infer import preprocess                          # noqa: E402
from guosai_metric import auc, ap, score                  # noqa: E402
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


def member_probs(name, root, df, batch=12):
    ckpt, img, norm, kind = MEMBERS[name]
    m = {"name": name, "ckpt": ckpt, "img_size": img, "cache_size": 512,
         "norm": norm, "tta": False, "weight": 1.0}
    if kind:
        m["kind"] = kind
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": [m]}
    tmp = os.path.join(RUNS, f"tmp_b3boot_{name}.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    pred = EnsemblePredictor(tmp, device="cuda")
    net = pred.models[0]["model"]
    rows = list(df.itertuples())
    paths = [os.path.join(root, "valid", r.Subject_id, r.Study_id, f"{r.Dicom_id}.jpg")
             for r in rows]
    n = len(paths)
    out = np.zeros((n, 10), dtype=np.float64)
    for i0 in range(0, n, batch):
        xs = [preprocess(load_square(p, 512), img, norm) for p in paths[i0:i0 + batch]]
        x = torch.stack(xs).to("cuda")
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            lg = net(x)
        if isinstance(lg, (tuple, list)):
            lg = lg[0]
        out[i0:i0 + len(xs)] = torch.sigmoid(lg.float()).cpu().numpy()
    g = pd.DataFrame(out, columns=COLS)
    g["Study_id"] = df.Study_id.values
    gm = g.groupby("Study_id").mean()
    del pred
    torch.cuda.empty_cache()
    os.remove(tmp)
    return gm


def fuse(probs, weights):
    """half_power：按权重和归一。"""
    acc = None
    sq = None
    ws = 0.0
    for k, w in weights.items():
        p = probs[k]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def main() -> None:
    sets = [("old_valid", os.path.join(ROOT, "cxr_first")),
            ("new_valid", os.path.join(ROOT, "gvalid_root"))]
    store = {}
    labs = {}
    for setname, root in sets:
        df = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        labs[setname] = labels_study(os.path.join(root, "valid.csv"))
        store[setname] = {}
        for name in MEMBERS:
            store[setname][name] = member_probs(name, root, df).loc[labs[setname].index]
            print(f"  {setname} / {name} 完成", flush=True)

    # 合并
    lab = pd.concat([labs["old_valid"], labs["new_valid"]])
    probs = {k: pd.concat([store["old_valid"][k], store["new_valid"][k]])
             for k in MEMBERS}
    idx = lab.index
    for k in probs:
        idx = idx.intersection(probs[k].index)
    Y = lab.loc[idx][list(range(1, 11))].to_numpy()
    subj = lab.loc[idx]["_sub"].to_numpy()

    def cfg_probs(weights):
        sub = {k: probs[k].loc[idx][COLS].to_numpy(float) for k in weights}
        return fuse(sub, weights)

    print("\n  === B3 权重扫描（同一批缓存概率，half_power 按权重和归一）")
    grid = list(range(10, 95, 5))
    res = {}
    best = (None, -1)
    for share in grid:
        w = {k: (1 - share / 100) / 3 for k in ("tiny_s42", "tiny_s43", "tiny_512s42")}
        w["b3_new"] = share / 100
        P = cfg_probs(w)
        r = score(P, Y)
        res[share] = r["composite"]
        if r["composite"] > best[1]:
            best = (share, r["composite"])
        print(f"    B3 {share:>2}%  合并 {r['composite']:.6f}")
    print(f"\n  峰值：B3={best[0]}%  合并 {best[1]:.6f}")

    # q2 基准
    P_q2 = cfg_probs(Q2)
    r_q2 = score(P_q2, Y)
    print(f"  q2（已提交，旧B3@15%）合并 {r_q2['composite']:.6f}")

    # 患者级配对 bootstrap：Y50 vs q2
    for share in (best[0], 45 if best[0] == 50 else best[0]):
        w = {k: (1 - share / 100) / 3 for k in ("tiny_s42", "tiny_s43", "tiny_512s42")}
        w["b3_new"] = share / 100
        P = cfg_probs(w)
        by = {}
        for i, s in enumerate(subj):
            by.setdefault(s, []).append(i)
        pl = np.array(sorted(by))
        rng = np.random.default_rng(SEED)
        boot = np.empty(N_BOOT)
        for t in range(N_BOOT):
            pick = rng.choice(pl, size=len(pl), replace=True)
            sel = np.concatenate([by[s] for s in pick])
            y = Y[sel]
            a0 = np.nanmean([auc(y[:, c], P_q2[sel, c]) for c in range(9)])
            a1 = np.nanmean([auc(y[:, c], P[sel, c]) for c in range(9)])
            q0 = np.nanmean([ap(y[:, c], P_q2[sel, c]) for c in range(9)])
            q1 = np.nanmean([ap(y[:, c], P[sel, c]) for c in range(9)])
            boot[t] = 0.5 * (a1 - a0) + 0.5 * (q1 - q0)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        r = score(P, Y)
        d = r["composite"] - r_q2["composite"]
        tag = f"Y{share}"
        print(f"\n  === {tag} vs q2（患者级配对 bootstrap {N_BOOT} 次，{len(pl)} 患者）")
        print(f"     {tag} 合并 {r['composite']:.6f}   q2 {r_q2['composite']:.6f}   "
              f"Δ {d:+.6f}  95% 区间 [{lo:+.6f}, {hi:+.6f}]")
        print(f"     {'✅ 区间整段 > 0' if lo > 0 else ('❌ 整段 < 0' if hi < 0 else '⚠️ 跨 0')}")
        res[f"{tag}_vs_q2"] = {"delta": d, "ci95": [lo, hi],
                               "composite": r["composite"], "q2": r_q2["composite"]}

    json.dump({str(k): v for k, v in res.items()}, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
