"""测每个集成成员的实际推理耗时，判断"B3 双尺度"能不能进包。

背景：评审 R1 说 B3 只占约 7 ms（75→82 ms，可接受）；我估 +20~25 ms（超 100 ms 上限）。
这个分歧必须有数据，否则会按错的成本假设做决策。

方法
----
在本地 4090D 上逐成员做**纯前向**微基准（batch 16，预热后取中位数），
再按 v5 实测的 75.35 ms/study、1.64 图/study 把相对占比换算成目标卡上的绝对耗时。
T4 绝对速度与 4090D 不同，但**相对占比**是稳的。

    python tools/bench_members.py
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import time

import torch

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")

# (显示名, ckpt, 分辨率, 包内权重占比)
MEMBERS = [
    ("Tiny448_s42", os.path.join(RUNS, "guosai_448_s42", "last.pt"), 448, 1 / 6),
    ("Tiny448_s43", os.path.join(RUNS, "guosai_448_s43", "last.pt"), 448, 1 / 6),
    ("Tiny512_s42(@448)", os.path.join(RUNS, "guosai_new42", "last.pt"), 448, 1 / 6),
    ("B3_384", os.path.join(RUNS, "guosai_b3_merged", "last.pt"), 384, 0.5),
    ("B3_448(额外一次)", os.path.join(RUNS, "guosai_b3_merged", "last.pt"), 448, 0.0),
]

sys.path.insert(0, os.path.join(ROOT, "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load_model(ckpt, size):
    from cxr.deploy import EnsemblePredictor
    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16",
            "members": [{"name": "m", "ckpt": ckpt, "img_size": size,
                         "cache_size": 512, "norm": "per_image", "tta": False, "weight": 1.0}]}
    tmp = os.path.join(RUNS, "_tmp_bench.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"))
    pred = EnsemblePredictor(tmp, device="cuda")
    os.remove(tmp)
    return pred.models[0]["model"]


def bench(model, size, batch=16, iters=60, warmup=20):
    x = torch.randn(batch, 1, size, size, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    return statistics.median(ts) / batch * 1000.0        # ms/图


def main() -> None:
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print("  %-20s %-8s %-12s %s" % ("成员", "分辨率", "ms/图(本地)", "相对占比"))
    per = {}
    total = 0.0
    for name, ck, size, _w in MEMBERS:
        if not os.path.exists(ck):
            print(f"  {name:<20} 缺权重 {ck}")
            continue
        m = load_model(ck, size)
        t = bench(m, size)
        per[name] = t
        total += t
        print("  %-20s %-8d %-12.3f" % (name, size, t))
        del m
        torch.cuda.empty_cache()

    print("\n  === 换算到目标卡（用 v5 实测 75.35 ms/study、1.64 图/study 定标）")
    base_ms_study = 75.35
    img_per_study = 1.64
    # 包的四个成员 = 前三只 + B3@384
    pkg = [n for n in per if n != "B3_448(额外一次)"]
    wsum = sum(per[n] for n in pkg)
    print("    包内四成员本地总耗时 %.3f ms/图 ⇒ 单图 %.2f ms/study"
          % (wsum, wsum * img_per_study))
    scale = base_ms_study / (wsum * img_per_study)      # 本地→目标卡的换算
    print("    换算系数（目标卡/本地）= %.3f" % scale)
    print("\n    %-22s %-14s %s" % ("配置", "目标卡 ms/study", "是否 <100"))
    for label, extra in (("现状（4 成员）", []), ("+B3 双尺度（多一次@448）", ["B3_448(额外一次)"]),
                         ("+四成员全双尺度", None)):
        if extra is None:
            print("    %-22s %-14s %s" % ("（四成员全双尺度需额外缓存，略）", "—", "—"))
            continue
        tot = sum(per[n] for n in pkg + extra)
        ms = tot * img_per_study * scale
        print("    %-22s %-14.2f %s" % (label, ms, "✅" if ms < 100 else "❌ 超限"))
        per.setdefault("_study", {})[label] = ms

    json.dump({k: v for k, v in per.items()}, open(
        os.path.join(ROOT, "reports", "成员耗时微基准.json"), "w", encoding="utf-8"),
        ensure_ascii=False, indent=1)
    print(f"\n  [wrote] reports/成员耗时微基准.json")


if __name__ == "__main__":
    main()
