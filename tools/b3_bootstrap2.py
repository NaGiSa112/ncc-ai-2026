"""B3 权重的两阶段分析：逐成员概率缓存 + 权重扫描 + 患者级配对 bootstrap。

为什么改成分两阶段
------------------
上一版把「逐成员前向（贵）」和「扫描 + bootstrap（便宜）」绑在一个进程里，
进程被杀就全丢。现在：

    阶段 1  逐成员概率 → runs/b3_probs/{set}__{member}.npz
            **每算完一个成员立刻落盘**，死了最多丢一个（~1 分钟）
    阶段 2  读缓存做权重扫描 + bootstrap
            **每算完一档立刻写 JSON**

用法
----
    python tools/b3_bootstrap2.py            # 自动跳过已缓存的成员
    python tools/b3_bootstrap2.py --clear    # 清缓存重算
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
MD = os.path.join(ROOT, "国赛", "提交材料_草稿", "model")
CACHE = os.path.join(RUNS, "b3_probs")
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
Q2 = {"tiny_s42": 0.2833, "tiny_s43": 0.2833, "tiny_512s42": 0.2833, "b3_old": 0.15}

SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(m: str) -> None:
    print(m, flush=True)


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


def compute_member(name, root, df):
    """算单个成员在单批上的 study 级概率（10 类）。"""
    import torch
    from cxr.cache import load_square
    from cxr.infer import preprocess
    from cxr.deploy import EnsemblePredictor

    ckpt, img, norm, kind = MEMBERS[name]
    m = {"name": name, "ckpt": ckpt, "img_size": img, "cache_size": 512,
         "norm": norm, "tta": False, "weight": 1.0}
    if kind:
        m["kind"] = kind
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": [m]}
    tmp = os.path.join(RUNS, f"tmp_b3b2_{name}.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    pred = EnsemblePredictor(tmp, device="cuda")
    net = pred.models[0]["model"]
    rows = list(df.itertuples())
    paths = [os.path.join(root, "valid", r.Subject_id, r.Study_id, f"{r.Dicom_id}.jpg")
             for r in rows]
    n = len(paths)
    out = np.zeros((n, 10), dtype=np.float64)
    for i0 in range(0, n, 12):
        xs = [preprocess(load_square(p, 512), img, norm) for p in paths[i0:i0 + 12]]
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
    try:
        os.remove(tmp)
    except OSError:
        pass
    return gm


def stage1():
    """逐成员算概率并缓存。每完成一个立刻 npz 落盘。"""
    os.makedirs(CACHE, exist_ok=True)
    for setname, root in SETS:
        df = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        lab = labels_study(os.path.join(root, "valid.csv"))
        np.save(os.path.join(CACHE, f"{setname}__labels.npy"),
                lab[[c for c in range(1, 11)]].to_numpy())
        np.save(os.path.join(CACHE, f"{setname}__subjects.npy"),
                lab["_sub"].to_numpy(dtype=object), allow_pickle=True)
        pd.Series(lab.index).to_csv(os.path.join(CACHE, f"{setname}__studyids.csv"),
                                    index=False, header=["Study_id"])
        for name in MEMBERS:
            fp = os.path.join(CACHE, f"{setname}__{name}.npz")
            if os.path.exists(fp):
                log(f"  [cache] {setname} / {name}")
                continue
            gm = compute_member(name, root, df)
            idx = lab.index.intersection(gm.index)
            np.savez(fp, study=np.array(idx, dtype=object),
                     prob=gm.loc[idx][COLS].to_numpy(np.float64))
            log(f"  [done ] {setname} / {name}  ({len(idx)} 检查)")


def load_cached(setname):
    ids = pd.read_csv(os.path.join(CACHE, f"{setname}__studyids.csv"))["Study_id"].astype(str)
    lab = np.load(os.path.join(CACHE, f"{setname}__labels.npy"))
    subj = np.load(os.path.join(CACHE, f"{setname}__subjects.npy"), allow_pickle=True)
    probs = {}
    for name in MEMBERS:
        z = np.load(os.path.join(CACHE, f"{setname}__{name}.npz"), allow_pickle=True)
        s = pd.Series(z["study"].astype(str))
        probs[name] = pd.DataFrame(z["prob"], columns=COLS, index=s.values)
    labdf = pd.DataFrame(lab, columns=list(range(1, 11)), index=ids.values)
    subdf = pd.Series(subj, index=ids.values)
    return labdf, subdf, probs


def fuse(probs, weights):
    acc = sq = None
    ws = 0.0
    for k, w in weights.items():
        p = probs[k]
        acc = w * p if acc is None else acc + w * p
        sq = w * p * p if sq is None else sq + w * p * p
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def stage2():
    from guosai_metric import auc, ap, score

    lab_all, sub_all, probs_all = [], [], {k: [] for k in MEMBERS}
    for setname, _ in SETS:
        lab, sub, probs = load_cached(setname)
        lab_all.append(lab)
        sub_all.append(sub)
        for k in MEMBERS:
            probs_all[k].append(probs[k])
    lab = pd.concat(lab_all)
    subj = pd.concat(sub_all).to_numpy()
    probs = {k: pd.concat(v) for k, v in probs_all.items()}
    idx = lab.index
    for k in probs:
        idx = idx.intersection(probs[k].index)
    Y = lab.loc[idx].to_numpy()
    subj = pd.Series(subj, index=lab.index).loc[idx].to_numpy()
    P = {k: probs[k].loc[idx].to_numpy(float) for k in probs}
    log(f"\n  合并评估集：{len(idx)} 检查 / {len(set(subj))} 患者")

    res = {"n_study": int(len(idx)), "n_patient": int(len(set(subj))), "scan": {}}
    partial = os.path.join(ROOT, "reports", "_b3scan_partial.json")

    def tw(share):
        w = {k: (1 - share / 100) / 3 for k in ("tiny_s42", "tiny_s43", "tiny_512s42")}
        w["b3_new"] = share / 100
        return w

    log("\n  === B3 权重扫描（缓存概率，秒级）")
    best = (None, -1.0)
    for share in range(10, 95, 5):
        r = score(fuse(P, tw(share)), Y)
        res["scan"][str(share)] = r["composite"]
        if r["composite"] > best[1]:
            best = (share, r["composite"])
        log(f"    B3 {share:>2}%  合并 {r['composite']:.6f}")
        json.dump(res, open(partial, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"\n  峰值：B3={best[0]}%  合并 {best[1]:.6f}")

    P_q2 = fuse(P, Q2)
    r_q2 = score(P_q2, Y)
    res["q2"] = {"composite": r_q2["composite"]}
    log(f"  q2（已提交，旧B3@15%）合并 {r_q2['composite']:.6f}")

    by = {}
    for i, s in enumerate(subj):
        by.setdefault(s, []).append(i)
    pl = np.array(sorted(by))
    rng = np.random.default_rng(SEED)

    for share in sorted({best[0], 45, 50}):
        Pc = fuse(P, tw(share))
        r = score(Pc, Y)
        boot = np.empty(N_BOOT)
        for t in range(N_BOOT):
            pick = rng.choice(pl, size=len(pl), replace=True)
            sel = np.concatenate([by[s] for s in pick])
            y = Y[sel]
            a0 = np.nanmean([auc(y[:, c], P_q2[sel, c]) for c in range(9)])
            a1 = np.nanmean([auc(y[:, c], Pc[sel, c]) for c in range(9)])
            q0 = np.nanmean([ap(y[:, c], P_q2[sel, c]) for c in range(9)])
            q1 = np.nanmean([ap(y[:, c], Pc[sel, c]) for c in range(9)])
            boot[t] = 0.5 * (a1 - a0) + 0.5 * (q1 - q0)
        lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
        d = r["composite"] - r_q2["composite"]
        tag = f"Y{share}"
        verdict = "✅ 区间整段 > 0" if lo > 0 else ("❌ 整段 < 0" if hi < 0 else "⚠️ 跨 0")
        log(f"\n  === {tag} vs q2（患者级配对 bootstrap {N_BOOT} 次）")
        log(f"     {tag} {r['composite']:.6f}   q2 {r_q2['composite']:.6f}   "
            f"Δ {d:+.6f}  95% [{lo:+.6f}, {hi:+.6f}]  {verdict}")
        res[f"{tag}_vs_q2"] = {"composite": r["composite"], "delta": d,
                               "ci95": [lo, hi], "verdict": verdict}
        json.dump(res, open(partial, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    try:
        os.remove(partial)
    except OSError:
        pass
    log(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


def main() -> None:
    if "--clear" in sys.argv and os.path.isdir(CACHE):
        for f in os.listdir(CACHE):
            os.remove(os.path.join(CACHE, f))
        log("  已清空缓存")
    log("=== 阶段 1：逐成员概率（增量落盘）===")
    stage1()
    log("\n=== 阶段 2：权重扫描 + bootstrap（增量落盘）===")
    stage2()


if __name__ == "__main__":
    main()
