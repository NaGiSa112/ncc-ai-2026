"""稀有类加权（pos_weight_power）的 A/B：B 臂训练。

动机
----
fold 5 尺子上首次量出逐类分辨率：**c1 的 AP 区间宽从 0.246 降到 0.047（5.2×）**
⇒ 以前"c1 要涨 0.25 才测得出"，现在涨 0.047 就测得动。
而 c1 的目标是复合分的 1/18 ⇒ **c1 的 AP 涨 0.10 值 +0.0056 复合分**。

这是目前理论杠杆最大的方向。

设计（单变量）
-------------
对照：`runs/fh_tiny448_s42`（Tiny@448、folds 0-4、12 轮、纯 BCE、无 pos_weight）
B 臂：**完全相同的配方，只加 `--pos-weight-power 0.5`**

代码里的实现（`train.py:328-333`）：
```
pw = (neg / pos) ** power          # 逐类
bce = BCEWithLogitsLoss(pos_weight=pw)
```
c1 最稀有 ⇒ 权重最高。所以这是"自动的稀有类强化"，不需要手写逐类权重。

⚠️ 历史目录 `cnxt_reg_pw05` 也是 power=0.5，但那是**旧 30k + 旧口径**，且没有在
5,771 患者的尺子上量过 c1 的 AP。本实验是它的国赛口径重做。

    python tools/train_posweight.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "fh_tiny448_s42_pw05")

COMMON = ["--cache-size", "512",
          "--lr-backbone", "0.0001", "--lr-head", "0.001",
          "--weight-decay", "0.1", "--warmup-epochs", "2.0",
          "--label-smooth", "0.03", "--mixup", "0.2", "--cutmix", "0.2",
          "--ema", "0.0", "--amp", "bf16",
          "--patient-smooth", "0.3", "--head-type", "lse",
          "--lse-alpha", "0.25", "--lse-tau", "1.0",
          "--rot-deg", "7.0", "--scale-min", "0.75",
          "--rbc-prob", "0.25", "--erase-prob", "0.25",
          "--workers", "0", "--distill-weight", "0.0",
          "--fold-csv", "merged/folds_merged.csv",
          "--valid-fold", "5", "--train-folds", "0,1,2,3,4",
          "--arch", "convnext_tiny", "--img-size", "448",
          "--batch-size", "16", "--epochs", "12",
          "--drop-path", "0.15", "--seed", "42",
          # ↓ 唯一改动：逐类 pos_weight（power=0.5），对照组是纯 BCE
          "--pos-weight-power", "0.5"]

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
    log = os.path.join(ROOT, "runs", "fh_pw05.log")
    print("  ▶ 稀有类加权训练（pos_weight_power=0.5，folds 0-4）")
    print("     对照：runs/fh_tiny448_s42（同配方，纯 BCE）")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60
    print(f"  {'✅' if p.returncode == 0 else '❌'} rc={p.returncode} {dt:.1f} 分钟")
    h = os.path.join(OUT, "history.json")
    if os.path.exists(h):
        hist = json.load(open(h, encoding="utf-8"))["history"]
        a = [r.get("val_auc") or 0 for r in hist]
        print(f"     {len(hist)} 轮  末轮 {a[-1]:.4f}（样本内，仅看有没有学到）")
    print("\n  下一步：tools/eval_pw05.py —— 在 fold 5 上比 c1/c2/c3 的 AP")


if __name__ == "__main__":
    main()
