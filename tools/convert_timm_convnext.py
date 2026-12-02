"""把 timm 的 convnext_tiny 权重转成 torchvision 命名（按实测结构精确对照）。

实测对照表
----------
timm                                    torchvision
stem.0 / stem.1                     →   features.0.0 / features.0.1
stages.0.blocks.*        (96)       →   features.1.*
stages.1.downsample.0 (LN 96)       →   features.2.1
stages.1.downsample.1 (Conv 96→192) →   features.2.0      # 子模块顺序相反
stages.1.blocks.*        (192)      →   features.3.*
stages.2.downsample.0/1  (192)      →   features.4.1 / features.4.0
stages.2.blocks.*        (384)      →   features.5.*
stages.3.downsample.0/1  (384)      →   features.6.1 / features.6.0
stages.3.blocks.*        (768)      →   features.7.*
head.norm.*              (768)      →   classifier.0.*
head.fc.*                           →   丢弃（自建多标签头）

块内：gamma→layer_scale(reshape)，conv_dw→block.0，norm→block.2，mlp.fc1→block.3，mlp.fc2→block.5

    python tools/convert_timm_convnext.py
"""
from __future__ import annotations

import os
import re
import sys

import torch
import torchvision as tv

SRC = r"E:\挑战赛\.pretrained\convnext_tiny_in12k_ft_in1k.safetensors"
DST = r"E:\挑战赛\.pretrained\convnext_tiny_in12k_ft_in1k_tv.pth"

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

BLK = re.compile(r"^stages\.(\d+)\.blocks\.(\d+)\.(.+)$")
DOWN = re.compile(r"^stages\.(\d+)\.downsample\.(\d+)\.(.+)$")


def map_one(k: str, v: torch.Tensor):
    m = BLK.match(k)
    if m:
        i, j, tail = int(m.group(1)), m.group(2), m.group(3)
        pre = f"features.{2 * i + 1}.{j}."
        if tail == "gamma" or tail.startswith("gamma."):
            return pre + "layer_scale", v.reshape(-1, 1, 1)
        if tail.startswith("conv_dw."):
            return pre + "block.0." + tail[len("conv_dw."):], v
        if tail.startswith("norm."):
            return pre + "block.2." + tail[len("norm."):], v
        if tail.startswith("mlp.fc1."):
            return pre + "block.3." + tail[len("mlp.fc1."):], v
        if tail.startswith("mlp.fc2."):
            return pre + "block.5." + tail[len("mlp.fc2."):], v
        return None, v
    m = DOWN.match(k)
    if m:
        i, sub, tail = int(m.group(1)), m.group(2), m.group(3)
        # 实测两边顺序一致：.0 = LayerNorm2d, .1 = Conv2d(2x2 stride 2)
        return f"features.{2 * i}.{sub}.{tail}", v
    if k.startswith("stem.0."):
        return "features.0.0." + k[len("stem.0."):], v
    if k.startswith("stem.1."):
        return "features.0.1." + k[len("stem.1."):], v
    if k.startswith("head.norm."):
        return "classifier.0." + k[len("head.norm."):], v
    return None, v


def main() -> None:
    import timm
    from safetensors.torch import load_file

    sd = load_file(SRC)
    print(f"  safetensors: {len(sd)} 个张量")
    tv_sd, skipped = {}, []
    for k, v in sd.items():
        nk, nv = map_one(k, v)
        if nk is None:
            skipped.append(k)
        else:
            tv_sd[nk] = nv.clone()
    print(f"  映射 {len(tv_sd)}，跳过 {len(skipped)}（{skipped}）")

    tvnet = tv.models.convnext_tiny(weights=None)
    want = {k for k in tvnet.state_dict() if not k.startswith("classifier.2")}
    missing = want - set(tv_sd.keys())
    extra = set(tv_sd.keys()) - set(tvnet.state_dict().keys())
    print(f"  需要 {len(want)}（不含分类头）；缺失 {len(missing)}，多余 {len(extra)}")
    if missing:
        print(f"    缺失: {sorted(missing)[:6]}")
    if extra:
        print(f"    多余: {sorted(extra)[:6]}")
    tvnet.load_state_dict(tv_sd, strict=False)
    tvnet.eval()

    ref = timm.create_model("convnext_tiny.in12k_ft_in1k", pretrained=False, num_classes=1000)
    ref.load_state_dict(sd, strict=False)
    ref.eval()
    torch.manual_seed(0)
    x = torch.randn(2, 3, 448, 448)
    with torch.no_grad():
        a = ref.forward_features(x)
        b = tvnet.features(x)
    a = a.mean((-2, -1)) if a.dim() == 4 else a
    b = b.mean((-2, -1)) if b.dim() == 4 else b
    d = (a - b).abs().max().item()
    rel = d / (a.abs().max().item() + 1e-9)
    print(f"  特征均值 max|Δ| = {d:.3e}（相对 {rel:.3e}）")
    ok = rel < 1e-4 and not missing and not extra
    print(f"  {'✅ 映射正确' if ok else '❌ 仍有问题'}")
    if ok:
        torch.save(tv_sd, DST)
        print(f"\n  [saved] {DST}（{os.path.getsize(DST)/1e6:.1f} MB）")
    else:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
