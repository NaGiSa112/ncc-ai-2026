"""Tiny@448 上的损失 A/B（纯 BCE vs ASL），干净早停 + 新综合分选轮。

为什么单独写一个：
- 原 `early_stop_ab.py` 写死 EfficientNet-B0，且 BCE 臂带 pos_weight=sqrt(neg/pos)；
  部署配方用的是**纯 BCE**，所以那次 A/B 混了"去掉类别加权"的效应。
- 这里 BCE 臂默认不带 pos_weight（`--bce-pos-weight` 可开，用于复现旧对照）。
- 选轮指标改成国赛新综合分 0.5*宏ROC + 0.5*宏PR（内层 10%），而不是纯 ROC。

    python es_tiny_asl_ab.py --arch tiny --loss bce --res 448 --epochs 12 --out runs_c/es_tiny_bce
    python es_tiny_asl_ab.py --arch tiny --loss asl --res 448 --epochs 12 --out runs_c/es_tiny_asl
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
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import ConvNeXt_Tiny_Weights, EfficientNet_B0_Weights
from torchvision.models import convnext_tiny, efficientnet_b0

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_soup import CACHE, CXR448, ASL  # noqa: E402
from kfold import build_df, fold_of_subject, predict_studies  # noqa: E402
from score_v2 import roc_auc, pr_auc  # noqa: E402

MEAN, STD = 0.449, 0.226


def build_model(arch: str, n_cls: int = 10):
    if arch == "b0":
        m = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        w = m.features[0][0].weight.data
        m.features[0][0] = nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False)
        with torch.no_grad():
            m.features[0][0].weight.copy_(w.sum(dim=1, keepdim=True))
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n_cls)
        return m
    if arch == "tiny":
        m = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        w = m.features[0][0].weight.data
        m.features[0][0] = nn.Conv2d(1, w.shape[0], kernel_size=4, stride=4, bias=True)
        with torch.no_grad():
            m.features[0][0].weight.copy_(w.sum(dim=1, keepdim=True))
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, n_cls)
        return m
    raise ValueError(f"unknown arch {arch}")


def metrics(Y, P):
    """返回 (macro_roc, macro_pr, composite)。"""
    r = float(np.nanmean([roc_auc(Y[:, c], P[:, c]) for c in range(Y.shape[1])]))
    p = float(np.nanmean([pr_auc(Y[:, c], P[:, c]) for c in range(Y.shape[1])]))
    return r, p, 0.5 * r + 0.5 * p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="tiny", choices=["tiny", "b0"])
    ap.add_argument("--loss", default="bce", choices=["bce", "asl"])
    ap.add_argument("--bce-pos-weight", action="store_true",
                    help="BCE 臂是否带 sqrt(neg/pos) 的 pos_weight（默认关＝部署配方的纯 BCE）")
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head-lr", type=float, default=2e-3)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--inner-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True

    df, Y = build_df()
    fold, _ = fold_of_subject(df, 2, 42)
    trmask, vamask = fold != a.fold, fold == a.fold

    tr_subj = df.Subject_id.values[trmask]
    subs = np.unique(tr_subj)
    rng = np.random.default_rng(a.seed)
    inner_val_subs = set(subs[rng.permutation(len(subs))[: max(2, int(len(subs) * a.inner_frac))]])
    is_inner = trmask & df.Subject_id.isin(inner_val_subs).values

    itr = np.flatnonzero(trmask & ~is_inner)
    iva = np.flatnonzero(is_inner)
    ova = np.flatnonzero(vamask)
    itr_rows, iva_rows, ova_rows = (df._npy_row.values[i] for i in (itr, iva, ova))
    itr_y, iva_y, ova_y = Y[itr], Y[iva], Y[ova]
    iva_st, ova_st = df.Study_id.values[iva], df.Study_id.values[ova]
    print(f"[data] arch={a.arch} loss={a.loss} posw={a.bce_pos_weight} | "
          f"inner-train {len(itr_rows)} / inner-val {len(iva_rows)} | outer {len(ova_rows)}", flush=True)

    if a.smoke:
        itr_rows = itr_rows[:600]
        itr_y = itr_y[:600]

    model = build_model(a.arch, 10).cuda()
    pos = itr_y.sum(0).clip(min=1)
    if a.loss == "bce":
        if a.bce_pos_weight:
            pw = torch.tensor(np.sqrt((len(itr_y) - pos) / pos), dtype=torch.float32).cuda()
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            loss_fn = nn.BCEWithLogitsLoss()
    else:
        loss_fn = ASL().cuda()

    head_mod = model.classifier
    hid = {id(p) for p in head_mod.parameters()}
    dec, nod, hed = [], [], []
    for _, p in model.named_parameters():
        (hed if id(p) in hid else nod if p.ndim <= 1 else dec).append(p)
    opt = torch.optim.AdamW([{"params": dec, "lr": a.lr, "weight_decay": 0.05},
                             {"params": nod, "lr": a.lr, "weight_decay": 0.0},
                             {"params": hed, "lr": a.head_lr, "weight_decay": 0.0}])

    def loader(rows, y, train):
        ds = CXR448(CACHE, rows, y, a.res, train)
        ds.mean, ds.std = MEAN, STD
        return DataLoader(ds, batch_size=a.bs, shuffle=train, drop_last=train, num_workers=0)

    dl_tr = loader(itr_rows, itr_y, True)
    dl_iva = loader(iva_rows, iva_y, False)
    dl_ova = loader(ova_rows, ova_y, False)

    spe = len(dl_tr)
    if a.smoke:
        spe = min(spe, 10)
    total, warm = a.epochs * spe, max(1, spe)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else
        0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))

    hist = []
    t0 = time.time()
    for ep in range(a.epochs):
        model.train()
        run = nb = 0
        te = time.time()
        for i, (x, y) in enumerate(dl_tr):
            if a.smoke and i >= 10:
                break
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = loss_fn(logits.float(), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            run += loss.item()
            nb += 1

        k_i, Pi, Yi = predict_studies(model, dl_iva, iva_st, False)
        r_in, p_in, c_in = metrics(Yi, Pi)
        k_o, Po, Yo = predict_studies(model, dl_ova, ova_st, False)
        r_out, p_out, c_out = metrics(Yo, Po)
        np.savez(os.path.join(a.out, f"ep{ep+1:02d}_outer.npz"), study=k_o, prob=Po, label=Yo)
        torch.save({"sd": model.state_dict(), "epoch": ep + 1}, os.path.join(a.out, f"ep{ep+1:02d}.pt"))
        hist.append({"epoch": ep + 1, "loss": round(run / max(1, nb), 4),
                     "inner_roc": round(r_in, 4), "inner_pr": round(p_in, 4),
                     "inner_comp": round(c_in, 4),
                     "outer_roc": round(r_out, 4), "outer_pr": round(p_out, 4),
                     "outer_comp": round(c_out, 4)})
        print(f"ep{ep+1}/{a.epochs} loss {run/max(1,nb):.4f} | inner {c_in:.4f} "
              f"(roc {r_in:.4f} pr {p_in:.4f}) | outer {c_out:.4f} | {time.time()-te:.0f}s", flush=True)

    json.dump({"arch": a.arch, "loss": a.loss, "bce_pos_weight": bool(a.bce_pos_weight),
               "res": a.res, "epochs": a.epochs, "inner_train": int(len(itr_rows)),
               "inner_val": int(len(iva_rows)), "outer_val": int(len(ova_rows)),
               "hist": hist, "minutes": round((time.time() - t0) / 60, 1)},
              open(os.path.join(a.out, "history.json"), "w"), indent=2)

    last = hist[-1]
    best_in = max(hist, key=lambda h: h["inner_comp"])
    best_out = max(hist, key=lambda h: h["outer_comp"])
    print("\n=== 三种口径（综合分）===")
    print(f" A 末轮 ep{last['epoch']:2d}        outer {last['outer_comp']:.4f}")
    print(f" B 峰值 ep{best_out['epoch']:2d}       outer {best_out['outer_comp']:.4f} "
          f"({best_out['outer_comp']-last['outer_comp']:+.4f}, 含选择偏差)")
    print(f" C 干净早停 ep{best_in['epoch']:2d}   outer {best_in['outer_comp']:.4f} "
          f"({best_in['outer_comp']-last['outer_comp']:+.4f}, 干净)")
    print(f" → 选 C = ep{best_in['epoch']} (inner {best_in['inner_comp']:.4f})")


if __name__ == "__main__":
    main()
