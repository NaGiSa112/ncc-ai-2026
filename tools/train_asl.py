"""ASL vs BCE 的部署配方确认实验（队友 B 建议的"确认实验"）。

来源
----
队友 B（Asteia）`t1-b-hrnet-w18` 分支 commit `effc502`：
`asl_ab_2026-12-03/README.md`
> 结论：ASL 相对纯 BCE 在国赛新指标下是正的：0.5898 → 0.5959（**+0.0061**），
> 配对 bootstrap 95%CI [+0.0032, +0.0096]（不含零）；wF1 +0.0070。
> 但他们自己明确写了限制与**建议的确认实验**：
> "配方不是部署配方（lr 2e-4/2e-3、wd 0.05、固定 mean/std、旧 30k 数据）……
>  建议：Tiny@448、纯 BCE vs ASL、folds 0–5 训练（合并数据）、内层 10% 早停、新综合分。"

本脚本做什么
------------
只训 **ASL 臂**，其余与本队部署配方**逐项一致**（这样与已有的 BCE 臂 `guosai_448_s42`
构成干净的单变量对照：**只差损失函数**）。

| 项 | BCE 臂（已有 `runs/guosai_448_s42`） | ASL 臂（本次） |
|---|---|---|
| 骨干 / 输入 | ConvNeXt-Tiny / 448 | 同 |
| 数据 | merged/folds_merged.csv，folds 0–5（43,445 图） | 同 |
| lr / wd | 1e-4 / 1e-3，wd 0.1 | 同 |
| 归一化 | per_image | 同 |
| 增强 | scale_min 0.75 / rot 7 / mixup 0.2 / cutmix 0.2 / erase 0.25 / dp 0.15 | 同 |
| patient_smooth / LSE 头 | 0.3 / α=0.25, τ=1.0 | 同 |
| 轮数 / seed / batch | 12 / 42 / 16 | 同 |
| **损失** | **BCE（无 pos_weight）** | **ASL（γ−=4, γ+=0, clip=0.05）** |

ASL 参数用我们自己代码的默认值，与队友那次完全一致。

    python tools/train_asl.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "grid_asl")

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
          "--arch", "convnext_tiny", "--img-size", "448",
          "--batch-size", "16", "--epochs", "12",
          "--drop-path", "0.15", "--seed", "42",
          # ↓ 唯一改动：BCE → ASL（γ−=4, γ+=0, clip=0.05，均为代码默认）
          "--loss", "asl", "--asl-gamma-pos", "0.0",
          "--asl-gamma-neg", "4.0", "--asl-clip", "0.05"]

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
    log = os.path.join(ROOT, "runs", "grid_asl.log")
    print(f"  ▶ ASL 臂训练 → {OUT}")
    print(f"     对照 BCE 臂：runs/guosai_448_s42（同配方，仅损失不同）")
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
    print("\n  下一步：v5 单槽替换 + 正式入口对照（tools/eval_asl.py），")
    print("  与 BCE 臂比主指标与患者配对区间。")


if __name__ == "__main__":
    main()
