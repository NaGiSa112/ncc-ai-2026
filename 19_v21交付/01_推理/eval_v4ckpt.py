"""在合并 valid 上为任意 v4 线 slim 权重（v17/v18/v21/v22/v23）出逐图概率。

v4 线全部成员的权重都是 {'slim','meta','auc','epoch'}，meta 里带 backbone 名与 size，
预处理一律：PIL 灰度 -> resize(size) BILINEAR -> /255 -> 复制 3 通道 -> ImageNet 归一化。
所以换成员只需按 meta.backbone 重建 timm 骨干，其余代码完全复用。

用法:
  python eval_v4ckpt.py <ckpt.pt> <out.csv> [split]
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import timm
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from preprocess_predict import Model  # noqa: E402

OLD = os.environ.get("CXR_OLD_ROOT", r"D:\xiangmu\x\01_数据\cxr_first\cxr_first")
NEW = os.environ.get("CXR_NEW_ROOT", r"D:\xiangmu\x\人工智能_国赛新增数据\人工智能_决赛")
BASE = os.environ.get("CXR_CSV_BASE", r"D:\xiangmu\x\16_决赛合并")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BS = 32


def to_tensor(path: str, size: int) -> torch.Tensor:
    from PIL import Image

    im = Image.open(path).resize((size, size), Image.BILINEAR)
    a = np.asarray(im, np.uint8)
    x = torch.from_numpy(a.copy()).float().div_(255.0)[None, None]
    x = x.repeat(1, 3, 1, 1)
    return (x - MEAN) / STD


def main() -> None:
    ckpt_path = sys.argv[1]
    out_path = sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else "valid"

    d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = d.get("meta", {})
    arch = meta.get("backbone") or meta.get("arch")
    size = int(meta.get("size") or meta.get("img_size") or 384)
    print(f"[ckpt] {os.path.basename(os.path.dirname(ckpt_path))}  arch={arch} "
          f"size={size}  auc={d.get('auc')}  ep={d.get('epoch')}", flush=True)

    bb = timm.create_model(arch, pretrained=False, num_classes=0, global_pool="")
    model = Model(bb, bb.num_features, lse_r=4.0)
    missing, unexpected = model.load_state_dict(d["slim"], strict=False)
    if missing or unexpected:
        print(f"[warn] missing={len(missing)} unexpected={len(unexpected)}")
    model = model.cuda().eval()

    df = pd.read_csv(os.path.join(BASE, "data", f"{split}.csv"))
    print(f"[data] {split}: {len(df):,} 图 / {df.Study_id.nunique():,} study", flush=True)

    probs = np.zeros((len(df), 10), np.float32)
    buf, idxs = [], []

    def flush():
        if not buf:
            return
        x = torch.cat(buf, 0).cuda().to(memory_format=torch.channels_last)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            l10, l9 = model(x)
        p = np.concatenate([torch.sigmoid(l9.float()).cpu().numpy(),
                            torch.sigmoid(l10.float()).cpu().numpy().reshape(-1, 1)], axis=1)
        probs[idxs] = p
        buf.clear()
        idxs.clear()

    for i, r in enumerate(df.itertuples()):
        src = "old" if int(r.Subject_id.split("_")[1]) < 12198 else "new"
        root = os.path.join(OLD if src == "old" else NEW, split)
        buf.append(to_tensor(os.path.join(root, r.Subject_id, r.Study_id,
                                         f"{r.Dicom_id}.jpg"), size))
        idxs.append(i)
        if len(buf) >= BS:
            flush()
            if (i + 1) % 512 == 0:
                print(f"  {i+1}/{len(df)}", flush=True)
    flush()

    out = df[["Dicom_id", "Study_id", "Subject_id", "Predict_class"]].copy()
    for k in range(10):
        out[f"p{k+1}"] = probs[:, k]
    out.to_csv(out_path, index=False, encoding="utf-8")
    json.dump({"arch": arch, "size": size, "auc_train": d.get("auc"), "epoch": d.get("epoch")},
              open(out_path + ".meta.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"[done] wrote {out_path}  p in [{probs.min():.4f}, {probs.max():.4f}]")


if __name__ == "__main__":
    main()
