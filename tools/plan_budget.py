"""成员方案的成本 / 体积核算（每次换方案自动算，避免手算错）。

两条硬约束（规则）
----------------
- `avg_cost ≤ 100 ms/study`（T4，三轮均值）
- 提交包权重体积 ≤ 500 MB（另有 VRAM 阈值 13,000 MB，多数情况不是瓶颈）

怎么算
------
1. 逐成员在**本地 4090D** 做纯前向微基准（batch 16，预热后取中位数），得到 ms/图；
   结果缓存到 `reports/成员耗时微基准_缓存.json`，同一权重不重复测。
2. 换算到目标卡：
   `target_ms_per_study = Σ(ms_per_img) × 1.64 图/study × 换算系数`
   其中 1.64 是**实测**的平均每 study 图数（43,445 图 / 26,513 study = 1.639）；
   换算系数由 v5 的实测 75.35 ms/study 反推（本地→T4 ≈ 12.06，随机器不同会变）。
3. 权重体积：直接用提交包里各权重文件的字节数。

    # 现役 v6
    python tools/plan_budget.py --members "tiny_s42=0.16667,tiny_s43=0.16667,tiny_512s42=0.16667,b3_new=0.5"

    # 提议的 v7（两只 B3）
    python tools/plan_budget.py --members "tiny_s42=0.16667,tiny_s43=0.16667,tiny_512s42=0.16667,b3_new=0.25,b3_448=0.25"
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

ROOT = r"E:\挑战赛"
RUNS = os.path.join(ROOT, "runs")
CACHE_JSON = os.path.join(ROOT, "reports", "成员耗时微基准_缓存.json")

# 成员注册表：名字 → (权重文件, 部署时的推理分辨率)
REGISTRY = {
    "tiny_s42":    (os.path.join(RUNS, "guosai_448_s42", "last.pt"), 448),
    "tiny_s43":    (os.path.join(RUNS, "guosai_448_s43", "last.pt"), 448),
    "tiny_512s42": (os.path.join(RUNS, "guosai_new42", "last.pt"), 448),
    "b3_new":      (os.path.join(RUNS, "guosai_b3_merged", "last.pt"), 384),
    "b3_448":      (os.path.join(RUNS, "guosai_b3_merged", "last.pt"), 448),
    # 尺寸占位：第二个 B3 seed 尚未训完时用它估算"多一只 B3"的成本/体积
    "b3_seed2":    (os.path.join(RUNS, "guosai_b3_merged", "last.pt"), 384),
}

MS_PER_STUDY_LIMIT = 100.0
WEIGHT_MB_LIMIT = 500.0
IMG_PER_STUDY = 43445 / 26513          # 1.639（实测）
# v6 在目标卡上的**实测**值（三轮均值），作为自校准锚点
V6_MEASURED_MS = 75.35
# v6 的四成员（锚点集合）：3 Tiny@448 + 1 B3@384
ANCHOR = [("tiny_s42", 448), ("tiny_s43", 448), ("tiny_512s42", 448), ("b3_new", 384)]

sys.path.insert(0, os.path.join(ROOT, "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def bench_raw(tag: str, ckpt: str, size: int) -> float:
    """返回 ms/图（batch 16，中位数）。**不缓存** —— 因为 GPU 负载会变，
    必须在同一次运行里测所有成员，用锚点自校准。"""
    import torch
    from cxr.deploy import EnsemblePredictor

    spec = {"fusion": "half_power", "graph_tiny": False, "amp": "fp16",
            "members": [{"name": tag, "ckpt": ckpt, "img_size": size,
                         "cache_size": 512, "norm": "per_image",
                         "tta": False, "weight": 1.0}]}
    tmp = os.path.join(RUNS, "_tmp_budget.json")
    json.dump(spec, open(tmp, "w", encoding="utf-8"))
    pred = EnsemblePredictor(tmp, device="cuda")
    model = pred.models[0]["model"]
    os.remove(tmp)

    x = torch.randn(16, 1, size, size, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for _ in range(15):
            model(x)
        torch.cuda.synchronize()
        ts = []
        for _ in range(50):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            torch.cuda.synchronize()
            ts.append(time.perf_counter() - t0)
    ms = statistics.median(ts) / 16 * 1000.0
    del model
    torch.cuda.empty_cache()
    return ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", required=True,
                    help="逗号分隔 name=weight，名字见 --list")
    ap.add_argument("--calibrate", action="store_true",
                    help="用本地实测重新标定 LOCAL_TO_TARGET（会跑一次全量基准）")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--label", default="方案")
    a = ap.parse_args()

    if a.list:
        print("  可用成员名：")
        for k, (ck, sz) in REGISTRY.items():
            ex = os.path.exists(ck)
            print(f"    {k:<12} @{sz}  {'✅' if ex else '❌ 缺文件'}  {os.path.relpath(ck, ROOT) if ex else ck}")
        return

    spec = []
    for part in a.members.split(","):
        k, w = part.split("=")
        k = k.strip()
        if k not in REGISTRY:
            raise SystemExit(f"未知成员 {k!r}，先用 --list 看可用的")
        spec.append((k, float(w)))
    wsum = sum(w for _k, w in spec)
    if abs(wsum - 1.0) > 0.02:
        print(f"  ⚠️ 权重和 = {wsum:.4f}，不是 1（融合会按比例归一，但请确认是有意的）")

    print(f"  === {a.label}：{a.members}")

    # ---- 先测锚点（v6 四成员），用于自校准；同一次运行内测完，GPU 负载条件一致 ----
    print("  [锚点] 测 v6 四成员（同一次运行内，负载条件一致）…")
    anchor_ms = {}
    for k, sz in ANCHOR:
        ck, _ = REGISTRY[k]
        anchor_ms[k] = bench_raw(k, ck, sz)
    anchor_sum = sum(anchor_ms.values())
    # 目标卡上 v6 实测 75.35 ms/study ⇒ 换算系数
    scale = V6_MEASURED_MS / (anchor_sum * IMG_PER_STUDY)
    print(f"   锚点逐图合计 {anchor_sum:.3f} ms/图  ⇒ 换算系数 {scale:.3f}"
          f"（锚定 v6 实测 {V6_MEASURED_MS:.2f} ms/study）")

    print(f"  {'成员':<14}{'分辨率':>6}{'权重':>9}{'ms/图':>10}{'文件 MB':>10}")
    total_ms_img = 0.0
    total_mb = 0.0
    rows = []
    for k, w in spec:
        ck, sz = REGISTRY[k]
        if not os.path.exists(ck):
            raise SystemExit(f"缺权重 {ck}")
        ms = anchor_ms.get(k) if (k, sz) in ANCHOR else bench_raw(k, ck, sz)
        if ms is None:
            ms = bench_raw(k, ck, sz)
        mb = os.path.getsize(ck) / 1e6
        total_ms_img += ms
        total_mb += mb
        rows.append((k, sz, w, ms, mb))
        print(f"  {k:<14}{sz:>6}{w:>9.4f}{ms:>10.3f}{mb:>10.1f}")

    ms_study = total_ms_img * IMG_PER_STUDY * scale
    print()
    print(f"  逐图合计        {total_ms_img:.3f} ms/图")
    print(f"  每 study 图数   {IMG_PER_STUDY:.3f}")
    print(f"  换算系数        {scale:.3f}（自校准：锚定 v6 的 75.35 ms/study）")
    print()
    ok_cost = ms_study <= MS_PER_STUDY_LIMIT
    ok_mb = total_mb <= WEIGHT_MB_LIMIT
    print(f"  ┌─ 预测 cost   {ms_study:7.2f} ms/study   上限 {MS_PER_STUDY_LIMIT:.0f}   "
          f"余量 {MS_PER_STUDY_LIMIT - ms_study:+.2f}   {'✅' if ok_cost else '❌ 超限'}")
    print(f"  └─ 权重体积   {total_mb:7.1f} MB           上限 {WEIGHT_MB_LIMIT:.0f}   "
          f"余量 {WEIGHT_MB_LIMIT - total_mb:+.1f}   {'✅' if ok_mb else '❌ 超限'}")

    print()
    print(f"  相对 v6 实测 {V6_MEASURED_MS:.2f} ms/study：{ms_study - V6_MEASURED_MS:+.2f} ms "
          f"（{(ms_study / V6_MEASURED_MS - 1) * 100:+.1f}%）")
    if not ok_cost:
        print("  ⚠️ cost 超限 ⇒ 必须减成员或降分辨率；规则允许 100–150 ms 但只有一次"
              "「只改实现不改权重」的重测机会，不要押这个。")
    print("\n  ⚠️ 这是**本地换算预测**，不是目标卡实测。"
          "改成员数的包必须上 T4 跑三轮（tools/remote_verify_v6.sh）。")

    out = {"label": a.label, "members": spec,
           "predicted_ms_per_study": round(ms_study, 2),
           "weight_mb": round(total_mb, 1),
           "ok_cost": ok_cost, "ok_weight": ok_mb,
           "per_member": [{"name": k, "size": sz, "weight": w,
                           "ms_per_img": ms, "mb": round(mb, 1)} for k, sz, w, ms, mb in rows]}
    json.dump(out, open(os.path.join(ROOT, "reports", "预算核算_最新.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
