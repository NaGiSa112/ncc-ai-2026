"""评估任意"部署候选成员"：在官方 valid 上做单槽替换，支持 CLAHE 与非标准分辨率。

为什么需要它（现有工具的缺口）
----------------------------
`tools/eval_single_slot.py` 跑的是**提交包内自带的** `predict_and_cost.py`。
那份代码没有 CLAHE，也不能给不同成员用不同预处理
⇒ 用它评一个 CLAHE 训练出来的模型，等于用错配的输入去做推理，数字无意义。

本脚本自己组织推理：
- 用 `src/cxr/infer.py` 的 `preprocess`（**已打 CLAHE 补丁**），
  通过环境变量 `CXR_CLAHE=1` 控制是否启用；
- 其余三个成员直接读 `runs/b3_probs` 里**已有的逐图概率缓存**（它们本来就是不带 CLAHE 训的）；
- 侧位加权 0.2、half_power 融合、study 级加权平均，与 v6 完全一致；
- 报告主指标、患者配对 bootstrap、逐类 AP。

    # 评一个 CLAHE 训练的 B3（替换 b3_new 槽）
    $env:CXR_CLAHE="1"
    python tools/eval_member_deploy.py --ckpt runs/b3_clahe/last.pt --tag b3_clahe --size 384 --slot b3_new

    # 评一个普通 16 轮 B3（无 CLAHE）
    python tools/eval_member_deploy.py --ckpt runs/b3_e16_s42/last.pt --tag b3_e16_s42 --size 384 --slot b3_new

    # 评一个 Tiny@448（替换 tiny_s42 槽）
    python tools/eval_member_deploy.py --ckpt runs/tiny448_s42_e20/last.pt --tag tiny_e20 --size 448 --slot tiny_s42

    # v7 方案：不加总量、把 B3 的 50% 拆成两个 seed（各 25%）
    python tools/eval_member_deploy.py --ckpt runs/guosai_grid_C1/last.pt --tag v7_c1_s43 --size 384 \
        --members "tiny_s42=0.1667,tiny_s43=0.1667,tiny_512s42=0.1667,b3_new=0.25,:new=0.25"
    # 注意：权重只按比例生效（ensemble() 会除以总和），绝对值不必凑成 1。
    # 输出 json 里会记下 members 方案，便于事后区分——多成员实验必须留这个。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
C = os.path.join(RUNS, "b3_probs")
OUT = os.path.join(ROOT, "reports")
COLS = [f"p{k}" for k in range(1, 11)]

SETS = [("old_valid", os.path.join(ROOT, "cxr_first")),
        ("new_valid", os.path.join(ROOT, "gvalid_root"))]

# v5/v6 的四槽与权重
SLOTS = {"tiny_s42": ("tiny_s42", 1 / 6), "tiny_s43": ("tiny_s43", 1 / 6),
         "tiny_512s42": ("tiny_512s42", 1 / 6), "b3_new": ("b3_new", 0.5)}

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from guosai_metric import auc, ap      # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def labels_of(root):
    d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
    lab = np.zeros((len(d), 10), dtype=int)
    for i, s in enumerate(d.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    o = pd.DataFrame(lab, columns=list(range(1, 11)))
    o["Study_id"] = d.Study_id.values
    return o.groupby("Study_id", sort=True).max()


def subj_of(root):
    d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
    return d.groupby("Study_id")["Subject_id"].first()


def load_cache_member(key):
    z1 = np.load(os.path.join(C, f"old_valid__{key}.npz"), allow_pickle=True)
    z2 = np.load(os.path.join(C, f"new_valid__{key}.npz"), allow_pickle=True)
    s = pd.Index(list(z1["study"].astype(str)) + list(z2["study"].astype(str)))
    return pd.DataFrame(np.vstack([z1["prob"], z2["prob"]]), columns=COLS, index=s)


def infer_member(ckpt, tag, size):
    """在官方 valid 上推理，逐图缓存。用 src/cxr/infer 的 preprocess（带 CLAHE 开关）。"""
    # EnsemblePredictor() 会把成员 ckpt 再拼一层 RUNS，所以这里必须先转成绝对路径
    #（docstring 里写的是 runs/xxx 这种相对路径，不转就会变成 runs/runs/xxx）
    if not os.path.isabs(ckpt):
        ckpt = os.path.join(ROOT, ckpt)
    use_clahe = os.environ.get("CXR_CLAHE", "").strip() not in ("", "0", "false", "False")
    # ViT 类（DINOv2 等）是固定位置编码，构造时必须给目标分辨率，否则默认 518
    # -> pos_embed 尺寸不匹配。cxr 的约定是用环境变量 CXR_TIMM_IMG_SIZE 传（不是 CLI）。
    os.environ["CXR_TIMM_IMG_SIZE"] = str(size)
    fp = os.path.join(C, f"deploy_{tag}_{size}{'_clahe' if use_clahe else ''}.npz")
    if os.path.exists(fp):
        z = np.load(fp, allow_pickle=True)
        print(f"    [cache] {tag} (clahe={use_clahe})")
        return pd.DataFrame(z["prob"], columns=COLS, index=pd.Index(z["study"].astype(str)))

    # 构造成员模型时优先用 src_guosai 的 cxr：
    #   src/cxr 的 timm 分支对 ViT 不按 img_size 构造（DINOv2 会退回 518），
    #   而 DINO 检查点的 pos_embed 是 448 的 1025，必炸 size mismatch。
    #   src_guosai 的 models.py 会按 CXR_TIMM_IMG_SIZE/img_size 正确构造。
    sys.path.insert(0, os.path.join(ROOT, "src_guosai"))
    from cxr.deploy import EnsemblePredictor
    from cxr.cache import load_square
    from cxr.infer import preprocess
    from pathlib import Path
    sys.path.insert(0, os.path.join(ROOT, "国赛", "提交材料_v6", "提交材料", "code"))
    from predict_and_cost import build_file_index, resolve_image

    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16",
            "members": [{"name": tag, "ckpt": ckpt, "img_size": size,
                         "cache_size": 512, "norm": "per_image",
                         "tta": False, "weight": 1.0}]}
    tmp = os.path.join(RUNS, "_tmp_deploy.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"))
    pred = EnsemblePredictor(tmp, device="cuda")
    model = pred.models[0]["model"]
    os.remove(tmp)

    stud, probs = [], []
    t0 = time.time()
    print(f"    推理 {tag}@{size}  clahe={use_clahe}")
    for setname, root in SETS:
        meta = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        index = build_file_index(root)
        paths = [resolve_image(r.to_dict(), Path(root), index) for _, r in meta.iterrows()]
        for i0 in range(0, len(meta), 32):
            sl = list(range(i0, min(i0 + 32, len(meta))))
            x = torch.stack([preprocess(load_square(str(paths[j]), 512), size, "per_image")
                             for j in sl]).cuda().float()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                lg = model(x)
            if isinstance(lg, (tuple, list)):
                lg = lg[0]
            probs.append(torch.sigmoid(lg.float()).cpu().numpy())
            stud.extend(meta.iloc[sl].Study_id.astype(str).tolist())
    P = np.vstack(probs)
    np.savez(fp, study=np.array(stud), prob=P)
    print(f"    ✅ {P.shape}  {time.time()-t0:.1f}s")
    df = pd.DataFrame(P, columns=COLS, index=pd.Index(stud))
    return df.groupby(level=0).mean()          # 同 study 多图先平均（与缓存口径一致）


def ensemble(probs):
    acc = sq = None
    ws = 0.0
    for k, (w, arr) in probs.items():
        acc = w * arr if acc is None else acc + w * arr
        sq = w * arr * arr if sq is None else sq + w * arr * arr
        ws += w
    return 0.5 * (acc / ws) + 0.5 * np.sqrt(np.maximum(sq / ws, 0.0))


def agg_study(lab, prob, lat):
    w = np.where(lat, 0.2, 1.0)
    d = pd.DataFrame(prob, columns=COLS)
    d["Study_id"] = lab.index.values[: len(prob)]
    d["_w"] = w
    num = d[COLS].mul(d["_w"], axis=0).groupby(d["Study_id"]).sum()
    den = d.groupby("Study_id")["_w"].sum()
    Pp = num.div(den, axis=0)
    idx = lab.index.intersection(Pp.index)
    return lab.loc[idx].to_numpy(), Pp.loc[idx][COLS].to_numpy(float), idx


def score(Y, P):
    a = np.nanmean([auc(Y[:, c], P[:, c]) for c in range(9)])
    q = np.nanmean([ap(Y[:, c], P[:, c]) for c in range(9)])
    return float(0.5 * a + 0.5 * q), float(a), float(q)


def view_positions():
    frames = []
    for _s, root in SETS:
        d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        frames.append(d[["Study_id", "ViewPosition"]])
    d = pd.concat(frames).drop_duplicates("Study_id").set_index("Study_id")
    lat = ("LL", "L", "LATERAL", "LAT", "L-LL")
    return d.ViewPosition.fillna("").astype(str).str.strip().str.upper().isin(lat)


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--ckpt", required=True)
    ap_.add_argument("--tag", required=True)
    ap_.add_argument("--size", type=int, required=True)
    ap_.add_argument("--slot", default="b3_new", choices=list(SLOTS))
    ap_.add_argument(
        "--members", default=None,
        help="显式成员权重，逗号分隔，':new' 代表本次传进来的 --ckpt。"
             "例：'tiny_s42=0.1667,tiny_s43=0.1667,tiny_512s42=0.1667,b3_new=0.25,:new=0.25'"
             "（不传则用 --slot 的单槽替换）")
    args = ap_.parse_args()

    labels = pd.concat([labels_of(r) for _s, r in SETS])
    labels = labels[~labels.index.duplicated(keep="first")]
    subj = pd.concat([subj_of(r) for _s, r in SETS])
    subj = subj[~subj.index.duplicated(keep="first")]
    lat_s = view_positions()

    # ---------- 解析成员方案 ----------
    if args.members:
        spec = []
        for part in args.members.split(","):
            k, w = part.split("=")
            spec.append((k.strip(), float(w)))
        for k, _w in spec:
            if k != ":new" and k not in SLOTS:
                raise SystemExit(f"未知成员 {k!r}；可用 {list(SLOTS)} 或 ':new'")
        need_new = any(k == ":new" for k, _ in spec)
        if not need_new:
            raise SystemExit("--members 里必须有 ':new' 代表被评估的权重")
    else:
        spec = [(k, SLOTS[k][1]) for k in SLOTS]
        for i, (k, w) in enumerate(spec):
            if k == args.slot:
                spec[i] = (":new", w)

    new = infer_member(args.ckpt, args.tag, args.size)

    idx = labels.index
    for k, _w in spec:
        if k == ":new":
            continue
        idx = idx.intersection(load_cache_member(k).index)
    idx = idx.intersection(new.index)

    lat = lat_s.loc[idx].to_numpy()
    Y = labels.loc[idx].to_numpy()

    # 基线固定为 v5/v6 的四槽
    base = {}
    for k, (_kk, w) in SLOTS.items():
        base[k] = (w, load_cache_member(k).loc[idx].to_numpy(float))
    Yb, Pb, ib = agg_study(pd.DataFrame(Y, index=idx), ensemble(base), lat)
    cb, ab, qb = score(Yb, Pb)

    # 实验方案
    exp = {}
    for k, w in spec:
        if k == ":new":
            exp[f"NEW({args.tag})"] = (w, new.loc[idx].to_numpy(float))
        else:
            exp[k] = (w, load_cache_member(k).loc[idx].to_numpy(float))
    Yn, Pn, inn = agg_study(pd.DataFrame(Y, index=idx), ensemble(exp), lat)
    cn, an, qn = score(Yn, Pn)

    plan = " + ".join(f"{k}@{w:.3f}" for k, w in spec)
    print(f"\n  === 官方 valid 合并（{len(idx)} study / {subj.loc[idx].nunique()} 患者）")
    print(f"    成员方案：{plan}")
    print(f"    v6 基线（原四槽）  宏AUC {ab:.4f} 宏AP {qb:.4f} 复合 {cb:.6f}")
    print(f"    本方案             宏AUC {an:.4f} 宏AP {qn:.4f} 复合 {cn:.6f}")
    print(f"    Δ = {cn-cb:+.6f}")

    print("\n  === 逐类 AP")
    per = {}
    for c in range(9):
        x, y = ap(Yn[:, c], Pb[:, c]), ap(Yn[:, c], Pn[:, c])
        per[f"c{c+1}"] = {"base": float(x), "new": float(y), "delta": float(y - x)}
        print("    c%-3d 基线 %-8.4f 新 %-8.4f %+.4f"
              % (c + 1, x, y, y - x))

    pats = subj.loc[idx].to_numpy()
    uniq = np.unique(pats)
    pos = {p: np.where(pats == p)[0] for p in uniq}
    rng = np.random.default_rng(20261204)
    ds = []
    for _ in range(2000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([pos[p] for p in pick])
        ds.append(score(Yn[rows], Pn[rows])[0] - score(Yb[rows], Pb[rows])[0])
    ds = np.array(ds)
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print(f"\n  === 患者配对 bootstrap（2,000 次，{len(uniq)} 患者）")
    print(f"    Δ {ds.mean():+.6f}  CI [{lo:+.6f}, {hi:+.6f}]  P(Δ>0) = {(ds>0).mean()*100:.1f}%")
    print(f"    ⚠️ 官方 valid 只有 {len(uniq)} 患者，配对分辨力约 ±0.007 ⇒ 只能判方向")

    json.dump({"tag": args.tag, "slot": args.slot, "size": args.size,
               "clahe": os.environ.get("CXR_CLAHE", "").strip() not in ("", "0"),
               "members": plan, "weights": {k: w for k, w in spec},
               "base": cb, "new": cn, "delta": cn - cb,
               "ci95": [float(lo), float(hi)], "p_gt0": float((ds > 0).mean()),
               "per_class": per, "n_study": int(len(idx)), "n_patient": int(len(uniq))},
              open(os.path.join(OUT, f"部署候选_{args.tag}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\n  [wrote] reports/部署候选_{args.tag}.json")


if __name__ == "__main__":
    main()
