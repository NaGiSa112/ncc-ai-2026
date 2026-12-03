"""R2 的随机裁剪 A/B：B 臂训练（scale_min 0.90）。

方案来源：`评审/R2_反馈.md`「12 月 3 日追加：Tiny@448 随机裁剪增强方案与排期」

| 设置 | A：现有对照 | B：新训练 |
|---|---|---|
| 模型 | v5 的 Tiny@448 seed42（`runs/guosai_448_s42/last.pt`） | 同架构、同预训练初始化，从同一起点重训 |
| 随机裁剪 | `--scale-min 0.75` | **`--scale-min 0.90`** |
| 其余 | 沿用 s42 的实际配置 | 完全一致，只改裁剪 |

**单变量**：只改 `scale_min`；seed、轮数、数据、优化器、其它增强全部不动。

关于 R2 的第 1 步（开训前看图复核）
------------------------------------
他要求"从官方训练集中取此前人工发现裁剪问题、且能辨认病灶位置的样本"。
**这批样本在我们的记录里不存在** —— 全库搜索只找到配置里的 `scale_min` 字段和
两份方案文档，没有任何带人工标记的样本清单或坐标。
⇒ 本脚本**跳过人工看图**，改为在 `tools/analyze_crop_geometry.py` 里做定量代理
（裁剪的几何分布：损失多少边缘、多少比例会切到边缘区域），并明确标注这是代理指标。

    python tools/train_scale90.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "grid_scale90")

# 与 guosai_448_s42 的实际配置逐项对齐，只把 scale_min 从 0.75 改为 0.90
COMMON = ["--cache-size", "512",
          "--lr-backbone", "0.0001", "--lr-head", "0.001",
          "--weight-decay", "0.1", "--warmup-epochs", "2.0",
          "--label-smooth", "0.03", "--mixup", "0.2", "--cutmix", "0.2",
          "--ema", "0.0", "--amp", "bf16",
          "--patient-smooth", "0.3", "--head-type", "lse",
          "--lse-alpha", "0.25", "--lse-tau", "1.0",
          "--rot-deg", "7.0", "--scale-min", "0.90",      # ← 唯一改动（A 臂为 0.75）
          "--rbc-prob", "0.25", "--erase-prob", "0.25",
          "--workers", "0", "--distill-weight", "0.0",   # worker 在轮边界重建时会崩（pickle/MemoryError），改单进程
          "--fold-csv", "merged/folds_merged.csv",
          "--valid-fold", "5", "--train-folds", "0,1,2,3,4,5",
          "--arch", "convnext_tiny", "--img-size", "448",
          "--batch-size", "16", "--epochs", "12",
          "--drop-path", "0.15", "--seed", "42"]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, ".pylibs"),
                                         os.path.join(ROOT, "src_guosai")])
    env["CXR_DATA"] = os.path.join(ROOT, "merged")
    env["CXR_EXTRA_ROOTS"] = os.path.join(ROOT, "cxr_first")
    env["CXR_CACHE"] = os.path.join(ROOT, "cache_merged512")
    env["CXR_ROOT_DIR"] = ROOT
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [PY, "-X", "utf8", "-u", "-m", "cxr.train", "--out-dir", OUT] + COMMON
    log = os.path.join(ROOT, "runs", "grid_scale90.log")
    print(f"  ▶ B 臂训练（scale_min 0.90）→ {OUT}")
    print(f"     对照 A 臂：runs/guosai_448_s42（scale_min 0.75）")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60
    print(f"  {'✅' if p.returncode == 0 else '❌'} rc={p.returncode} {dt:.1f} 分钟")
    h = os.path.join(OUT, "history.json")
    if os.path.exists(h):
        hist = json.load(open(h, encoding="utf-8"))["history"]
        a = [r.get("val_auc") or 0 for r in hist]
        print(f"     {len(hist)} 轮  末轮 {a[-1]:.4f}  最优 e{a.index(max(a))+1} {max(a):.4f}"
              "（**样本内，不可作晋级依据** —— R2 第 2 步）")
    print("\n  下一步（R2 第 3 步）：在 v5 里**只替换 seed42 那只 Tiny**，")
    print("  走同一正式入口，按 Study_id 对齐旧 859 / 新 700 / 合并 1,559，做患者配对 bootstrap。")


if __name__ == "__main__":
    main()
