"""侧位权重扫描：study 内多图聚合时，LL / LATERAL 该不该降权。

为什么这是最后一个没测过的廉价杠杆
----------------------------------
规则第六条允许"同一 study 内多图聚合"，我们一直用**等权平均**。
队友的配置用 `AP/PA/PA LLD = 1.0`、`LL/LATERAL = 0.4`（即侧位降权到 40%）。

我们当初做过侧位加权，但因为**分块把 study 切断**和**缩放让概率 >1** 两个 bug 直接关掉了
（`USE_LATERAL_WEIGHT=False`），**在九类口径上从没干净测过**。

本脚本
------
1. 逐成员算**逐图**概率（缓存到 runs/view_probs/，避免重复推理）
2. 按不同侧位权重在 study 内聚合成 study 级概率
3. 用 v5 的配比融合，比较主指标

    python tools/sweep_lateral_weight.py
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
CACHE = os.path.join(RUNS, "view_probs")
OUT = os.path.join(ROOT, "reports", "侧位权重扫描_2026-12-02.json")
COLS = [f"p{k}" for k in range(1, 11)]

MEMBERS = {
    "tiny_s42": (os.path.join(RUNS, "guosai_448_s42", "last.pt"), 448, "per_image", None),
    "tiny_s43": (os.path.join(RUNS, "guosai_448_s43", "last.pt"), 448, "per_image", None),
    "tiny_512s42": (os.path.join(RUNS, "guosai_new42", "last.pt"), 448, "per_image", None),
    "b3_new": (os.path.join(RUNS, "guosai_b3_merged", "last.pt"), 384, "per_image", None),
}
W = {"tiny_s42": 0.5 / 3, "tiny_s43": 0.5 / 3, "tiny_512s42": 0.5 / 3, "b3_new": 0.5}
SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap                  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def study_laterality(view):
    """判定该图是否为侧位。"""
    v = str(view or "").upper().replace(" ", "")
    return v in ("LL", "LATERAL", "L", "LLD", "PALATERAL", "LATERALLL")


def compute_view_probs(name, root, df):
    """逐图概率（不是 study 级）。"""
    from cxr.cache import load_square
    from cxr.infer import preprocess
    from cxr.deploy import EnsemblePredictor

    ckpt, img, norm, kind = MEMBERS[name]
    m = {"name": name, "ckpt": ckpt, "img_size": img, "cache_size": 512,
         "norm": norm, "tta": False, "weight": 1.0}
    if kind:
        m["kind"] = kind
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16", "members": [m]}
    tmp = os.path.join(RUNS, f"tmp_view_{name}.json")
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
    del pred
    torch.cuda.empty_cache()
    try:
        os.remove(tmp)
    except OSError:
        pass
    return out


def main() -> None:
    os.makedirs(CACHE, exist_ok=True)
    frames = {}
    for setname, root in SETS:
        df = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        if "ViewPosition" not in df.columns:
            print(f"  ⚠️ {setname} 没有 ViewPosition 列，可用列: {list(df.columns)}")
        # 直接对列做映射最稳（itertuples 的属性访问在本环境曾静默给出全 False）
        if "ViewPosition" in df.columns:
            lat = df["ViewPosition"].map(study_laterality).to_numpy(dtype=bool)
        else:
            lat = np.zeros(len(df), dtype=bool)
        np.save(os.path.join(CACHE, f"{setname}__is_lat.npy"), lat)
        print(f"    is_lat: {int(lat.sum())}/{len(lat)}")
        df[["Study_id", "Dicom_id", "Subject_id"]].to_csv(
            os.path.join(CACHE, f"{setname}__meta.csv"), index=False)
        print(f"  {setname}: {len(df)} 图，侧位 {int(lat.sum())} 张 "
              f"({lat.mean()*100:.1f}%)")
        for name in MEMBERS:
            fp = os.path.join(CACHE, f"{setname}__{name}.npy")
            if os.path.exists(fp):
                print(f"    [cache] {name}")
                continue
            vp = compute_view_probs(name, root, df)
            np.save(fp, vp)
            print(f"    [done ] {name}  {vp.shape}")

    # 聚合 + 扫描
    print("\n  === 侧位权重扫描（study 内聚合时 LL/LATERAL 的权重）")
    data = {}
    for setname, root in SETS:
        meta = pd.read_csv(os.path.join(CACHE, f"{setname}__meta.csv"), dtype=str)
        lat = np.load(os.path.join(CACHE, f"{setname}__is_lat.npy"))
        vp = {k: np.load(os.path.join(CACHE, f"{setname}__{k}.npy")) for k in MEMBERS}
        data[setname] = (meta, lat, vp)

    from cxr.cache import label_matrix  # noqa: F401  仅为兼容导入

    def labels_study(root):
        d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        lab = np.zeros((len(d), 10), dtype=int)
        for i, s in enumerate(d.Predict_class):
            for x in str(s).replace(" ", "").split(";"):
                if x.strip().isdigit():
                    lab[i, int(x) - 1] = 1
        o = pd.DataFrame(lab, columns=list(range(1, 11)))
        o["Study_id"] = d.Study_id.values
        return o.groupby("Study_id", sort=True).max()

    Ys, Ps = [], []
    for lw in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
        subs = {}
        for setname, root in SETS:
            meta, lat, vp = data[setname]
            w_img = np.where(lat, lw, 1.0)
            stud = meta.Study_id.values
            fused = np.zeros((len(meta), 10))
            ws = sum(W.values())
            acc = np.zeros((len(meta), 10))
            sq = np.zeros((len(meta), 10))
            for k, w in W.items():
                acc += w * vp[k]
                sq += w * vp[k] ** 2
            m = acc / ws
            s = np.sqrt(np.maximum(sq / ws, 0.0))
            fused = 0.5 * m + 0.5 * s
            f = pd.DataFrame(fused, columns=COLS)
            f["Study_id"] = stud
            f["_w"] = w_img
            num = f[COLS].mul(f["_w"], axis=0).groupby(f["Study_id"]).sum()
            den = f.groupby("Study_id")["_w"].sum()
            gp = num.div(den, axis=0)
            subs[setname] = gp
        # 合并评估
        lab = pd.concat([labels_study(SETS[0][1]), labels_study(SETS[1][1])])
        gp = pd.concat([subs[SETS[0][0]], subs[SETS[1][0]]])
        idx = lab.index.intersection(gp.index)
        Y = lab.loc[idx].to_numpy()
        P = gp.loc[idx][COLS].to_numpy(float)
        a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
        q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
        print("    侧位权重 %.1f  宏AUC %.6f  宏PR %.6f  主指标 %.6f"
              % (lw, a, q, 0.5 * a + 0.5 * q))

    print("\n  说明：权重 1.0 = 现用等权；0.4 = 队友配方；0.0 = 只用非侧位图")


if __name__ == "__main__":
    main()
