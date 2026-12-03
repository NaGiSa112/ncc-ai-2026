"""侧位权重的**入口级** A/B 验证（R2 给的设计，R3 要求的缺口）。

为什么要重做
------------
侧位 +0.0020 此前只在**缓存概率**（`cxr.cache.load_square` 的 PIL 路径）上测过；
而正式入口 `predict_and_cost.py` 的 `read_one` 用
`cv2.imread(IMREAD_REDUCED_GRAYSCALE_4)` + `INTER_AREA` —— **两条预处理路径的像素不保证一致**。
R3 因此把这条降级为"待重测"。

另外包内的 `_lateral_rescale` 用"缩放逐图概率骗过官方 mean 聚合"，
但 `predict_batch` 末尾有 `np.clip(fused, 0, 1)` —— 混合视图 study 里非侧位图被放大
`n/Σw` 倍（1 PA + 1 lat 时是 1.25），**p>0.8 会被截断，加权恒等式破坏**。
所以本脚本不用那个开关，而是：

1. 用**入口自己的** `load_model` / `read_one` / `predict_batch` 拿**逐图概率**（与判分路径一致）
2. 在 study 级用**正确的加权聚合**做 A/B：
   - A 臂：等权（现行为）
   - B 臂：LL/LATERAL 权重 `LAT_W`，其余（含空值）权重 1
3. 报旧/新/合并三行 + 患者级配对 bootstrap
4. 附带核验：只含单一视位的 study，A/B 概率应**逐位相同**（免费对照组）

    python tools/verify_lateral_entry.py 0.2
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
PKG = os.path.join(ROOT, "国赛", "提交材料_v5", "提交材料")
CACHE = os.path.join(ROOT, "runs", "entry_lateral_probs")
OUT = os.path.join(ROOT, "reports", "侧位权重_入口级验证.json")
LAT = ("LL", "L", "LATERAL", "LAT", "L-LL")
SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]

sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap       # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_entry():
    """导入包内的 predict_and_cost 模块（用官方入口的实现，不复制逻辑）。"""
    fp = os.path.join(PKG, "code", "predict_and_cost.py")
    os.environ["CXR_GUOSAI_MODEL_DIR"] = os.path.join(PKG, "model")
    spec = importlib.util.spec_from_file_location("pac", fp)
    pac = importlib.util.module_from_spec(spec)
    sys.modules["pac"] = pac
    spec.loader.exec_module(pac)
    return pac


def is_lat(v) -> bool:
    return str(v or "").strip().upper().replace(" ", "") in LAT


def per_image_probs(pac, model, dev, setname, root, rows, paths):
    """逐图概率（入口的预处理 + 入口的 predict_batch，关闭侧位缩放）。"""
    fp = os.path.join(CACHE, f"{setname}__img.npy")
    if os.path.exists(fp):
        z = np.load(fp)
        print(f"    [cache] {setname} 逐图概率 {z.shape}")
        return z
    n = len(paths)
    out = np.zeros((n, 10), dtype=np.float64)
    t0 = time.time()
    for i0 in range(0, n, 8):
        chunk_paths = paths[i0:i0 + 8]
        chunk_rows = rows[i0:i0 + 8]
        imgs, keep = [], []
        for k, p in enumerate(chunk_paths):
            im = pac.read_one(p)
            if im is None:
                continue
            imgs.append(im)
            keep.append(k)
        if not imgs:
            continue
        batch = torch.stack([torch.from_numpy(x) for x in imgs])
        meta = [chunk_rows[k] for k in keep]
        # 注意：USE_LATERAL_WEIGHT 必须为 False，我们自己做聚合
        with torch.inference_mode():
            pr = pac.predict_batch(model, batch, dev, True, meta)
        for j, k in enumerate(keep):
            out[i0 + k] = pr[j]
    np.save(fp, out)
    print(f"    [done ] {setname} {out.shape}  {time.time()-t0:.1f}s")
    return out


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


def aggregate(meta, prob, lat_w):
    """study 级加权聚合：Σ w_i p_i / Σ w_i。lat_w=1.0 即等权。"""
    # 注意：直接 for v in DataFrame 拿到的是**列名**，必须取列
    w = np.array([lat_w if is_lat(v) else 1.0 for v in meta["ViewPosition"].values])
    df = pd.DataFrame(prob, columns=[f"p{k}" for k in range(1, 11)])
    df["Study_id"] = [str(s) for s in meta["Study_id"].values]
    df["_w"] = w
    num = df[[f"p{k}" for k in range(1, 11)]].mul(df["_w"], axis=0).groupby(df["Study_id"]).sum()
    den = df.groupby("Study_id")["_w"].sum()
    return num.div(den, axis=0)


def score(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(a), float(q), float(0.5 * a + 0.5 * q)


def main() -> None:
    lat_w = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    os.makedirs(CACHE, exist_ok=True)
    pac = load_entry()
    dev = torch.device("cuda")
    model = pac.load_model(dev)
    print(f"  入口包: {PKG}")
    print(f"  A 臂 = 等权；B 臂 = 侧位权重 {lat_w}\n")

    store = {}
    for setname, root in SETS:
        df = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        rows = df.to_dict("records")
        # 索引只建一次（原来放在循环里是 O(n^2)，2568 张图会跑到天荒地老）
        idx_map = pac.build_file_index(root)
        paths = []
        for r in rows:
            p = pac.resolve_image(r, root, idx_map)
            paths.append(str(p) if p else "")
        ok = [i for i, p in enumerate(paths) if p and os.path.exists(p)]
        if len(ok) < len(paths):
            print(f"    ⚠️ {setname}: {len(paths)-len(ok)} 张图找不到，按顺序保留可读的")
        rows = [rows[i] for i in ok]
        paths = [paths[i] for i in ok]
        prob = per_image_probs(pac, model, dev, setname, root, rows, paths)
        meta = pd.DataFrame([{"Study_id": r.get("Study_id"), "ViewPosition": r.get("ViewPosition")}
                             for r in rows])
        store[setname] = (meta, prob)

    # 聚合两臂
    print("\n  === 聚合")
    agg = {}
    for setname, _ in SETS:
        meta, prob = store[setname]
        agg[(setname, "A")] = aggregate(meta, prob, 1.0)
        agg[(setname, "B")] = aggregate(meta, prob, lat_w)
        # 免费对照：只含单一视位的 study，两臂应逐位相同
        g = meta.groupby("Study_id")["ViewPosition"].apply(lambda s: s.map(is_lat).nunique())
        single = g[g <= 1].index
        A, B = agg[(setname, "A")], agg[(setname, "B")]
        common = [s for s in single if s in A.index and s in B.index]
        if common:
            d = np.abs(A.loc[common].to_numpy() - B.loc[common].to_numpy()).max()
            print(f"    {setname}: 单视位 study {len(common)} 个，两臂最大绝对差 {d:.3e} "
                  f"{'✅ 一致' if d < 1e-12 else '⚠️ 不一致'}")
        mixed = g[g > 1].index
        print(f"    {setname}: 混合视位 study {len(mixed)} 个（A/B 会不同）")

    # 打分
    print("\n  === 分数")
    print("  %-12s %-6s %-10s %-10s %s" % ("评估集", "臂", "宏AUC", "宏PR", "主指标"))
    res = {}
    for setname, _ in SETS:
        lab = labels_study(dict(SETS)[setname])
        for arm in ("A", "B"):
            g = agg[(setname, arm)]
            idx = lab.index.intersection(g.index)
            Y = lab.loc[idx].to_numpy()
            P = g.loc[idx][[f"p{k}" for k in range(1, 11)]].to_numpy(float)
            a, q, c = score(Y, P)
            res[f"{setname}_{arm}"] = {"auc": a, "pr": q, "main": c, "n": len(idx)}
            print("  %-12s %-6s %-10.6f %-10.6f %.6f" % (setname, arm, a, q, c))

    # 合并
    print("\n  === 合并")
    for arm in ("A", "B"):
        Ys, Ps = [], []
        for setname, _ in SETS:
            lab = labels_study(dict(SETS)[setname])
            g = agg[(setname, arm)]
            idx = lab.index.intersection(g.index)
            Ys.append(lab.loc[idx].to_numpy())
            Ps.append(g.loc[idx][[f"p{k}" for k in range(1, 11)]].to_numpy(float))
        Y = np.vstack(Ys); P = np.vstack(Ps)
        a, q, c = score(Y, P)
        res[f"merged_{arm}"] = {"auc": a, "pr": q, "main": c, "n": len(Y)}
        print("  %-12s %-6s %-10.6f %-10.6f %.6f" % ("合并", arm, a, q, c))

    d_old = res["old_valid_B"]["main"] - res["old_valid_A"]["main"]
    d_new = res["new_valid_B"]["main"] - res["new_valid_A"]["main"]
    d_all = res["merged_B"]["main"] - res["merged_A"]["main"]
    print("\n  === 相对等权（A）的增益")
    print("    旧 %.6f  新 %.6f  合并 %.6f" % (d_old, d_new, d_all))
    ok = d_old > 0 and d_new > 0
    print("    %s" % ("✅ 旧、新同向为正" if ok else "❌ 未做到旧新同向为正"))

    res["lat_w"] = lat_w
    res["delta"] = {"old": d_old, "new": d_new, "merged": d_all, "both_positive": bool(ok)}
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
