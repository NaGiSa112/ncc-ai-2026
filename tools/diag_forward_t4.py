"""在 T4 上拆解单成员前向的耗时构成，找与队友 11.31 ms 的差距。

队友：ConvNeXt-Tiny@448、batch 2（原图+翻转），T4 实测 **11.31 ms**
我们：1 Tiny + B3 的 infer = **119.1 ms**（T4），单成员约 100 ms 量级

候选原因（逐项计时）：
    1. `F.interpolate(antialias=True)` —— PyTorch 的 antialias 在 CUDA 上是分离滤波
    2. per_image 归一化的两次全图归约
    3. LSE 池化头
    4. 输入 544 vs 448（FLOPs 1.47×）
    5. fp16 autocast vs INT8

路径自适应：脚本可放在包根目录，也可在别处；自动向上找到含 code/ 与 model/ 的目录。

    python diag_forward_t4.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))


def find_root() -> str:
    cands = [HERE, os.path.dirname(HERE), "/root/guosai_t4_test",
             r"E:\挑战赛\国赛\提交材料_草稿", r"E:\挑战赛\国赛\guosai_t4_test"]
    for c in cands:
        if os.path.isdir(os.path.join(c, "code")) and os.path.isdir(os.path.join(c, "model")):
            return c
    raise SystemExit(f"找不到同时含 code/ 与 model/ 的目录，试过: {cands}")


ROOT = find_root()
CACHE = 512

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def bench(fn, warm=5, rep=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(rep):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / rep * 1000


def main() -> None:
    sys.path.insert(0, os.path.join(ROOT, "code"))
    print(f"  bundle root = {ROOT}")
    print(f"  device={torch.cuda.get_device_name(0)}  torch={torch.__version__}")
    from utils.cxr.deploy import EnsemblePredictor
    dev = torch.device("cuda")
    pred = EnsemblePredictor(os.path.join(ROOT, "model", "deploy.json"), device="cuda")
    res = {}
    picked = pred.models[:1] + pred.models[-1:]
    for cfg in picked:
        net, size = cfg["model"], int(cfg["img_size"])
        rec = {"img_size": size, "norm": cfg["norm"]}
        print(f"\n  === {cfg['name']}  img={size}  norm={cfg['norm']}")
        for n_img in (1, 2):
            x = torch.rand(n_img, 1, CACHE, CACHE, device=dev) * 255.0
            t_aa = bench(lambda x=x: F.interpolate(x, size=(size, size), mode="bilinear",
                                                   align_corners=False, antialias=True))
            t_na = bench(lambda x=x: F.interpolate(x, size=(size, size), mode="bilinear",
                                                   align_corners=False))
            print(f"     n={n_img}  interpolate   antialias {t_aa:6.2f} ms | 无 {t_na:6.2f} ms")
            rec[f"n{n_img}_interp_aa"] = round(t_aa, 2)
            rec[f"n{n_img}_interp_na"] = round(t_na, 2)

            xi = F.interpolate(x, size=(size, size), mode="bilinear",
                               align_corners=False, antialias=True)
            if cfg["norm"] == "imagenet3":
                xi3 = (xi / 255.0).repeat(1, 3, 1, 1)
                mu = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1)
                sd = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
                xb = torch.cat([(xi3 - mu) / sd] * 1, 0)
                xb = torch.cat([xb, torch.flip(xb, dims=[-1])], 0)
            else:
                t_norm = bench(lambda xi=xi: (xi - xi.mean(dim=(1, 2, 3), keepdim=True))
                               / xi.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-3))
                print(f"     n={n_img}  per_image 归一化      {t_norm:6.2f} ms")
                rec[f"n{n_img}_norm"] = round(t_norm, 2)
                mu = xi.mean(dim=(1, 2, 3), keepdim=True)
                sd = xi.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-3)
                xn = (xi - mu) / sd
                xb = torch.cat([xn, torch.flip(xn, dims=[-1])], 0)

            t_fwd = bench(lambda: [net(xb) for _ in [0]][0])
            print(f"     n={n_img}  前向(含TTA 批={xb.shape[0]}) fp16autocast {t_fwd:6.2f} ms")
            rec[f"n{n_img}_fwd_fp16"] = round(t_fwd, 2)

            def fwd32():
                with torch.inference_mode():
                    return net(xb.float())
            t32 = bench(fwd32)
            print(f"     n={n_img}  前向 fp32                    {t32:6.2f} ms")
            rec[f"n{n_img}_fwd_fp32"] = round(t32, 2)
        res[cfg["name"]] = rec
    out = os.path.join(ROOT, "T4_forward_breakdown.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n  [wrote] {out}")


if __name__ == "__main__":
    main()
