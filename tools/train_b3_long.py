"""B3 训练轮次 A/B：20 轮 vs 12 轮（合并数据，直接可交）。

动机（评审 R1 从尺子边界推出来的）
---------------------------------
同一个 B3 在两个数据规模下的相对强弱是反的：

| | B3 − Tiny |
|---|---:|
| fold 5（30k 训练） | **−0.0100**（弱） |
| 官方 valid（43k 部署） | **+0.0034**（强） |

⇒ **B3 从额外 13,101 张图里吃到的红利远大于 Tiny** ⇒ B3 在 30k 上很可能是**欠训**。
⇒ 如果 12 轮不够，**20 轮**应该能补。

⚠️ 注意：这条假设的直接推论是"30k 上的 B3 欠训"。但**部署的 B3 是 43k 训的**，
所以本实验测的是"**更多轮次对合并数据上的 B3 有没有用**"，这与欠训假设不完全等价。
它值得跑，因为它是唯一**由数据推出来**的配方方向，而不是拍脑袋。

设计（单变量）
-------------
对照：`runs/guosai_b3_merged`（B3@384、合并数据、12 轮、seed42）
B 臂：**完全相同，只把 epochs 从 12 改成 20**

    python tools/train_b3_long.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "b3_merged_e20")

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
          "--valid-fold", "5", "--train-folds", "0,1,2,3,4,5",
          "--arch", "efficientnet_b3", "--img-size", "384",
          "--batch-size", "12", "--drop-path", "0.10", "--seed", "42",
          # ↓ 唯一改动：12 → 20 轮
          "--epochs", "20"]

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
    log = os.path.join(ROOT, "runs", "b3_e20.log")
    print("  ▶ B3@384 20 轮（合并 43k）")
    print("     对照：runs/guosai_b3_merged（同配方，12 轮）")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60
    print(f"  {'✅' if p.returncode == 0 else '❌'} rc={p.returncode} {dt:.1f} 分钟")
    h = os.path.join(OUT, "history.json")
    if os.path.exists(h):
        hist = json.load(open(h, encoding="utf-8"))["history"]
        a = [r.get("val_auc") or 0 for r in hist]
        print(f"     {len(hist)} 轮 末轮 {a[-1]:.4f} 最优 e{a.index(max(a))+1} {max(a):.4f}（样本内）")
    print("\n  下一步：tools/eval_single_slot.py runs/b3_merged_e20/last.pt b3e20")
    print("  （v5 单槽替换：把 b3_merged 换成 20 轮版，其余三只与 Gate/侧位不动）")


if __name__ == "__main__":
    main()
