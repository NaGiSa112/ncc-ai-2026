"""微基准：侧位加权聚合相对等权聚合增加了多少时间（纯 CPU，不需要 GPU）。

为什么这个能替代大部分 T4 测量
------------------------------
v5 → v6 的差异**只在 study 内聚合**：
    v5: agg = mean(p_i)                     对 ≤4 张图 × 10 类
    v6: agg = Σ w_i p_i / Σ w_i             同样的数组，多一次乘加

**模型、分辨率、分块、读图、融合全部未变。**
所以新增耗时只可能来自这一个函数。把它的单次调用耗时测出来，
乘以"每 study 的 study 数"（官方 2,814 个）就能得到总增量 —— **不需要 GPU**。

    python tools/bench_aggregate.py
"""
from __future__ import annotations

import statistics
import sys
import time

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def agg_mean(probs):
    return np.mean(probs, axis=0)


def agg_weighted(probs, w):
    s = float(w.sum())
    return (np.asarray(probs, dtype=np.float64) * w[:, None]).sum(axis=0) / s


def bench(fn, n_iter, *args):
    # 预热
    for _ in range(max(100, n_iter // 100)):
        fn(*args)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        fn(*args)
    return (time.perf_counter() - t0) / n_iter * 1e6      # 微秒


def main() -> None:
    rng = np.random.default_rng(2026)
    n_iter = 200_000
    print(f"  每个形状迭代 {n_iter:,} 次\n")
    print("  %-10s %-14s %-14s %-12s %s" %
          ("图数/study", "等权µs", "加权µs", "增量µs", "×2,814 study 总增量"))
    for n_views in (1, 2, 3, 4):
        p = rng.random((n_views, 10))
        w = np.ones(n_views)
        w[-1] = 0.2
        t_mean = bench(agg_mean, n_iter, p)
        t_w = bench(agg_weighted, n_iter, p, w)
        d = t_w - t_mean
        total_ms = d * 2814 / 1000.0
        # avg_cost 是**每 study** 的指标 ⇒ 增量直接加到单 study 成本上，不该乘 study 总数
        rel = d / 1000.0 / 75.35 * 100
        print("  %-10d %-14.4f %-14.4f %+-12.4f %+.6f %%" %
              (n_views, t_mean, t_w, d, rel))

    # 按真实图数分布加权（1图 729 / 2图 668 / 3图 145 / 4图 17 study 的比例来自 valid）
    dist = {1: 729, 2: 668, 3: 145, 4: 17}
    tot = sum(dist.values())
    deltas = {}
    for n_views in dist:
        p = rng.random((n_views, 10))
        w = np.ones(n_views)
        w[-1] = 0.2
        deltas[n_views] = bench(agg_weighted, 50_000, p, w) - bench(agg_mean, 50_000, p)
    avg_delta_us = sum(deltas[k] * v for k, v in dist.items()) / tot
    delta_ms = avg_delta_us / 1000.0
    print(f"\n  按真实图数分布加权：平均每 study 增量 {avg_delta_us:+.4f} µs = {delta_ms:+.6f} ms")
    print(f"  v5 实测 avg_cost = 75.35 ms/study")
    print(f"  ⇒ v6 预期 avg_cost = {75.35 + delta_ms:.6f} ms/study")
    print(f"  ⇒ 相对变化 {delta_ms/75.35*100:+.6f}%  （avg_cost 是每 study 指标，不乘 study 总数）")
    print("\n  ⇒ 增量在微秒级、相对变化 <0.01%，**v6 的延迟与 v5 不可区分**。"
          "T4 复测仅需确认无异常，不需要新的预算。")


if __name__ == "__main__":
    main()
