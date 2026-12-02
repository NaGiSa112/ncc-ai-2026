"""单 Tiny 换槽：只替换 `2 Tiny + B3` 里的 `cnxt512_pat_e12`，其余全部固定。

对照设计（回答"多出的 8,000 个检查能否提分"）
--------------------------------------------
  旧臂 = 现役 cnxt512_pat_e12（旧 30,344 图训练）
  新臂 = runs/guosai_new42/last.pt（合并 43,445 图训练）
  其余成员（cnxt512_pat_s43_e12、donor_v21）、融合权重、检查内聚合方式全部固定。

评估集（三批分别报，避免被合并均值掩盖）
----------------------------------------
  old valid  859 检查
  new valid  700 检查（新增，未参与任何训练）
  merged   1,559 检查
指标：国赛主指标 = 0.5·九类宏AUC + 0.5·九类宏PR-AUC（官方等权 mean 聚合，无跨 study 聚合）
区间：患者级 bootstrap 2000 次，seed 20261126

    python tools/eval_tiny_swap.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch

ROOT = r"E:\挑战赛"
REL = os.path.join(ROOT, "releases", "final_day_seed44_2026-11-13")
MD = os.path.join(ROOT, "国赛", "提交材料_草稿", "model")
NEW_TINY = os.path.join(ROOT, "runs", "guosai_new42", "last.pt")
GVAL_ROOT = os.path.join(ROOT, "gvalid_root")
OUT = os.path.join(ROOT, "reports", "国赛单Tiny换槽_2026-12-02.json")
COLS = [f"p{k}" for k in range(1, 11)]
N_BOOT, SEED = 2000, 20261126

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from cxr.cache import parse_label_string                  # noqa: E402
from guosai_metric import auc, ap, score                   # noqa: E402
from cxr.deploy import EnsemblePredictor                   # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def prep_gvalid() -> None:
    """把新 valid 挂到 CXR_DATA 约定的目录结构下（valid/<subj>/<study>/<dicom>.jpg）。"""
    os.makedirs(GVAL_ROOT, exist_ok=True)
    src_dir = os.path.join(ROOT, "国赛数据", "人工智能_决赛", "valid")
    dst_dir = os.path.join(GVAL_ROOT, "valid")
    if not os.path.exists(dst_dir):
        import subprocess
        r = subprocess.run(["cmd", "/c", "mklink", "/J", dst_dir, src_dir],
                           capture_output=True, text=True)
        print(f"  junction: {(r.stdout or r.stderr).strip()[:80]}")
    shutil.copy2(os.path.join(ROOT, "国赛数据", "人工智能_决赛", "valid.csv"),
                 os.path.join(GVAL_ROOT, "valid.csv"))


def labels_of(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, dtype=str)
    lab = np.zeros((len(df), 10), dtype=int)
    for i, s in enumerate(df.Predict_class):
        for x in str(s).replace(" ", "").split(";"):
            if x.strip().isdigit():
                lab[i, int(x) - 1] = 1
    out = pd.DataFrame(lab, columns=list(range(1, 11)))
    out["Study_id"] = df.Study_id.values
    out["_sub"] = df.Subject_id.values
    # 标签表原本是"每图一行"；预测是"每检查一行"。同一 study 内各图标签一致
    # （已核对过全部四份清单），所以按 Study_id 取 max 聚合，患者取 first。
    agg = {c: "max" for c in range(1, 11)}
    agg["_sub"] = "first"
    return out.groupby("Study_id", sort=True).agg(agg)


def _image_path(root: str, split: str, subj: str, study: str, dicom: str) -> str:
    return os.path.join(root, split, subj, study, f"{dicom}.jpg")


def run_arm(ckpt: str, tag: str, df: pd.DataFrame, root: str) -> pd.DataFrame:
    """逐成员批处理推理 + half_power 融合；路径显式传入，不依赖模块级 DATA。"""
    from cxr.cache import load_square
    from cxr.infer import preprocess

    def forward_tta_batch(net, x, tta):
        """批内 TTA。注意：包里的 `forward_tta` 是按**单图**写的
        （`(p[:1] + p[1:])[0]/2`），传多图批次会把 TTA 平均完全错位 ——
        这也是本次评估第一版数值异常（宏AUC 0.570）的原因。这里按批重写。"""
        B = x.shape[0]
        xb = torch.cat([x, torch.flip(x, dims=[-1])], dim=0) if tta else x
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            logits = net(xb)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        p = torch.sigmoid(logits.float()).cpu().numpy()
        return (p[:B] + p[B:]) / 2.0 if tta else p[:B]

    spec = json.load(open(os.path.join(MD, "deploy_2tiny_b3.json"), encoding="utf-8"))
    spec["graph_tiny"] = False
    for m in spec["members"]:
        m["ckpt"] = os.path.abspath(os.path.join(MD, m["ckpt"].replace("model/", "")))
        if m["name"] == "cnxt512_pat_e12":
            m["ckpt"] = os.path.abspath(ckpt)
    tmp = os.path.join(ROOT, "runs", f"tmp_swap_{tag}.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)

    pred = EnsemblePredictor(tmp, device="cuda")
    pred.amp = "fp16"
    n = len(df)
    acc = np.zeros((n, 10), dtype=np.float64)
    acc_sq = np.zeros_like(acc)
    wsum = 0.0
    rows = list(df.itertuples())
    paths = [_image_path(root, "valid", r.Subject_id, r.Study_id, r.Dicom_id) for r in rows]
    missing = [p_ for p_ in paths if not os.path.exists(p_)]
    if missing:
        raise SystemExit(f"{tag}: 缺 {len(missing)} 张图，例如 {missing[0]}")

    BATCH = 8
    for m in pred.models:
        net = m["model"]
        for i0 in range(0, n, BATCH):
            xs = []
            for pth in paths[i0:i0 + BATCH]:
                img = load_square(pth, m["cache_size"])
                xs.append(preprocess(img, m["img_size"], m["norm"]))
            x = torch.stack(xs).to("cuda")
            p = forward_tta_batch(net, x, tta=bool(m["tta"]))
            acc[i0:i0 + len(xs)] += m["weight"] * p
            acc_sq[i0:i0 + len(xs)] += m["weight"] * np.square(p)
            wsum += 0.0  # 权重在循环外累加，见下
        wsum += m["weight"]
    fused = 0.5 * (acc / wsum) + 0.5 * np.sqrt(np.maximum(acc_sq / wsum, 0.0))

    g = pd.DataFrame(fused, columns=COLS)
    g["Study_id"] = df.Study_id.values
    gm = g.groupby("Study_id").mean()                 # 官方等权 mean
    del pred
    torch.cuda.empty_cache()
    os.remove(tmp)
    return gm


def eval_set(name: str, gm_old: pd.DataFrame, gm_new: pd.DataFrame, lab: pd.DataFrame) -> dict:
    idx = lab.index.intersection(gm_old.index).intersection(gm_new.index)
    Y = lab.loc[idx][list(range(1, 11))].to_numpy()
    Po = gm_old.loc[idx][COLS].to_numpy(float)
    Pn = gm_new.loc[idx][COLS].to_numpy(float)
    subj = lab.loc[idx]["_sub"].to_numpy()
    ro, rn = score(Po, Y), score(Pn, Y)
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
        a0 = np.nanmean([auc(y[:, c], Po[sel, c]) for c in range(9)])
        a1 = np.nanmean([auc(y[:, c], Pn[sel, c]) for c in range(9)])
        q0 = np.nanmean([ap(y[:, c], Po[sel, c]) for c in range(9)])
        q1 = np.nanmean([ap(y[:, c], Pn[sel, c]) for c in range(9)])
        boot[t] = 0.5 * (a1 - a0) + 0.5 * (q1 - q0)
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    out = {"n_study": int(len(idx)), "n_patient": int(len(pl)),
           "old": {"composite": ro["composite"], "macro_auc": ro["macro_auc"],
                   "macro_ap": ro["macro_ap"],
                   "weak_ap": {c: ro["per_class"][c]["ap"] for c in (1, 4, 8)}},
           "new": {"composite": rn["composite"], "macro_auc": rn["macro_auc"],
                   "macro_ap": rn["macro_ap"],
                   "weak_ap": {c: rn["per_class"][c]["ap"] for c in (1, 4, 8)}},
           "delta": rn["composite"] - ro["composite"], "ci95": [lo, hi],
           "d_auc": rn["macro_auc"] - ro["macro_auc"],
           "d_ap": rn["macro_ap"] - ro["macro_ap"]}
    print(f"\n  === {name}（{len(idx)} 检查 / {len(pl)} 患者）")
    print(f"     旧臂 composite {ro['composite']:.6f}   新臂 {rn['composite']:.6f}   "
          f"Δ {out['delta']:+.6f}  [{lo:+.6f}, {hi:+.6f}]  "
          f"{'✅整段>0' if lo > 0 else ('❌整段<0' if hi < 0 else '跨0')}")
    print(f"     宏AUC {ro['macro_auc']:.6f} → {rn['macro_auc']:.6f} ({out['d_auc']:+.6f})   "
          f"宏PR {ro['macro_ap']:.6f} → {rn['macro_ap']:.6f} ({out['d_ap']:+.6f})")
    print(f"     弱类 AP：类1 {ro['per_class'][1]['ap']:.4f}→{rn['per_class'][1]['ap']:.4f}  "
          f"类4 {ro['per_class'][4]['ap']:.4f}→{rn['per_class'][4]['ap']:.4f}  "
          f"类8 {ro['per_class'][8]['ap']:.4f}→{rn['per_class'][8]['ap']:.4f}")
    return out


def main() -> None:
    if not os.path.exists(NEW_TINY):
        raise SystemExit(f"新 Tiny 不存在: {NEW_TINY}（训练还没跑完？）")
    prep_gvalid()
    old_tiny = os.path.join(MD, "cnxt512_pat_e12.pt")
    res = {"new_tiny": NEW_TINY, "old_tiny": old_tiny, "sets": {}}

    for name, root, csv in (
            ("old_valid", os.path.join(ROOT, "cxr_first"), "valid"),
            ("new_valid", GVAL_ROOT, "valid")):
        df = pd.read_csv(os.path.join(root, f"{csv}.csv"), dtype=str)
        lab = labels_of(os.path.join(root, f"{csv}.csv"))   # 已按 Study_id 聚合
        print(f"\n  ▶ {name}: {len(df)} 图 / {df.Study_id.nunique()} study")
        gm_old = run_arm(old_tiny, f"{name}_old", df, root)
        gm_new = run_arm(NEW_TINY, f"{name}_new", df, root)
        res["sets"][name] = eval_set(name, gm_old, gm_new, lab)
        gm_old.to_csv(os.path.join(ROOT, "runs", f"swap_{name}_old.csv"))
        gm_new.to_csv(os.path.join(ROOT, "runs", f"swap_{name}_new.csv"))

    # 合并:concat 两批
    old_all = pd.concat([pd.read_csv(os.path.join(ROOT, "runs", f"swap_old_valid_{a}.csv"), index_col=0)
                         for a in ("old", "new")])
    new_all = pd.concat([pd.read_csv(os.path.join(ROOT, "runs", f"swap_new_valid_{a}.csv"), index_col=0)
                         for a in ("old", "new")])
    lab_parts = []
    for root in (os.path.join(ROOT, "cxr_first"), GVAL_ROOT):
        d = pd.read_csv(os.path.join(root, "valid.csv"), dtype=str)
        lab_parts.append(labels_of(os.path.join(root, "valid.csv")))
    lab_all = pd.concat(lab_parts)
    res["sets"]["merged_valid"] = eval_set("merged_valid", old_all, new_all, lab_all)

    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
