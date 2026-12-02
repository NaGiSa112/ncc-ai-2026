"""在 T4 上扫「分辨率 × TTA」对单 study 前向耗时的影响，找出能进 100 ms 的组合。

背景（T4 实测）
--------------
Tiny@544 前向：批2(1图+TTA)=42.6 ms，批4(2图+TTA)=85.2 ms；B3@384：14.1 / 26.6 ms。
读图约 30 ms/study。因此 infer 预算 ≈ 70 ms。

两个旋钮：
  A. 降分辨率：FLOPs ∝ size²（544→448 是 0.68×，→384 是 0.50×）
  B. 去 TTA：批大小减半，前向次数不变但每批图数减半 ⇒ 约 2× 提速

本脚本按「1 个 Tiny + B3」的真实组成，量各种组合下 1 图/2 图 study 的前向耗时。

    python sweep_size_tta_t4.py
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
    for c in [HERE, os.path.dirname(HERE), "/root/guosai_t4_test",
              r"E:\挑战赛\国赛\提交材料_草稿"]:
        if os.path.isdir(os.path.join(c, "code")) and os.path.isdir(os.path.join(c, "model")):
            return c
    raise SystemExit("找不到 bundle 根目录")


ROOT = find_root()
CACHE = 512
SIZES = (544, 512, 448, 384)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def bench(fn, warm=3, rep=10):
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
    print(f"  device={torch.cuda.get_device_name(0)} torch={torch.__version__}")
    from utils.cxr.deploy import EnsemblePredictor
    dev = torch.device("cuda")
    pred = EnsemblePredictor(os.path.join(ROOT, "model", "deploy.json"), device="cuda")
    tiny = next(m for m in pred.models if m["name"].startswith("cnxt"))
    b3 = next(m for m in pred.models if m["name"] == "donor_v21")
    print(f"  Tiny={tiny['name']}  B3={b3['name']}")

    res = {}
    print("\n  %-6s %-5s %-8s %10s %10s %12s" % ("size", "tta", "图数", "Tiny ms", "B3 ms", "Tiny+B3 ms"))
    for size in SIZES:
        for tta in (True, False):
            for n_img in (1, 2):
                x = torch.rand(n_img, 1, CACHE, CACHE, device=dev) * 255.0
                xi = F.interpolate(x, size=(size, size), mode="bilinear",
                                   align_corners=False, antialias=True)
                mu = xi.mean(dim=(1, 2, 3), keepdim=True)
                sd = xi.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-3)
                xn = (xi - mu) / sd
                xt = torch.cat([xn, torch.flip(xn, dims=[-1])], 0) if tta else xn

                xi3 = F.interpolate(x, size=(384, 384), mode="bilinear",
                                    align_corners=False, antialias=True)
                x3 = (xi3 / 255.0).repeat(1, 3, 1, 1)
                m3 = torch.tensor([.485, .456, .406], device=dev).view(1, 3, 1, 1)
                s3 = torch.tensor([.229, .224, .225], device=dev).view(1, 3, 1, 1)
                x3 = (x3 - m3) / s3
                xb3 = torch.cat([x3, torch.flip(x3, dims=[-1])], 0) if tta else x3

                def run(net, xx):
                    def f():
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                            return net(xx)
                    return bench(f)

                t_tiny = run(tiny["model"], xt)
                t_b3 = run(b3["model"], xb3)
                key = f"size{size}_tta{int(tta)}_n{n_img}"
                res[key] = {"tiny": round(t_tiny, 2), "b3": round(t_b3, 2),
                            "total": round(t_tiny + t_b3, 2)}
                print("  %-6d %-5s %-8d %10.2f %10.2f %12.2f" % (
                    size, "on" if tta else "off", n_img, t_tiny, t_b3, t_tiny + t_b3))
        print()
    out = os.path.join(ROOT, "T4_size_tta_sweep.json")
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"  [wrote] {out}")
    print("\n  判据：infer 预算 ≈ 70 ms（=100 − 读图 30）")
    print("  注意：读图 30 ms 是 32 核机器上测的，官方 8 核会更慢")


if __name__ == "__main__":
    main()
