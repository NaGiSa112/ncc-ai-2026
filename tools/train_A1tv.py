"""重训一只 **torchvision 版** convnext_small（A1tv），用于进提交包。

为什么要重训而不是转换
----------------------
A1 是用 `timm:convnext_small.fb_in22k_ft_in1k` 训的，参数名是 `backbone.net.*`；
而提交包内的 `cxr/models.py` 只支持 torchvision 架构（参数名 `backbone.0.*`），
且**没有 timm 支持**。

往包里加 timm 依赖有实打实的风险：平台环境未必装了 timm，一旦 import 失败整轮不出分。
把 timm checkpoint 转成 torchvision 命名又是一次容易出错的映射。

⇒ 直接用 `--arch convnext_small`（torchvision）重训，参数名天然匹配，包内零改动。

与 A1 的差异（已知且可接受）
--------------------------
起点不同：A1 用 timm 的 in22k→in1k（top-1 84.0%），
A1tv 用 torchvision 的 fb_in1k（82.5%）。其余配方完全一致。
若 A1tv 的增益明显小于 A1，说明起点质量在这里是重要的。

    python tools/train_A1tv.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
OUT = os.path.join(ROOT, "runs", "grid_A1tv")

COMMON = ["--cache-size", "512",
          "--lr-backbone", "0.0001", "--lr-head", "0.001",
          "--weight-decay", "0.1", "--warmup-epochs", "2.0",
          "--label-smooth", "0.03", "--mixup", "0.2", "--cutmix", "0.2",
          "--ema", "0.0", "--amp", "bf16",
          "--patient-smooth", "0.3", "--head-type", "lse",
          "--lse-alpha", "0.25", "--lse-tau", "1.0",
          "--rot-deg", "7.0", "--scale-min", "0.75",
          "--rbc-prob", "0.25", "--erase-prob", "0.25",
          "--workers", "2", "--distill-weight", "0.0",
          "--fold-csv", "merged/folds_merged.csv",
          "--valid-fold", "5", "--train-folds", "0,1,2,3,4,5",
          "--arch", "convnext_small", "--img-size", "448",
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
    log = os.path.join(ROOT, "runs", "grid_A1tv.log")
    print(f"  ▶ 训练 convnext_small（torchvision）→ {OUT}")
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60
    print(f"  {'✅' if p.returncode == 0 else '❌'} rc={p.returncode} {dt:.1f} 分钟")
    h = os.path.join(OUT, "history.json")
    if os.path.exists(h):
        hist = json.load(open(h, encoding="utf-8"))["history"]
        a = [r.get("val_auc") or 0 for r in hist]
        print(f"     轮数 {len(hist)}  末轮 {a[-1]:.4f}  最优 e{a.index(max(a))+1} {max(a):.4f}"
              "（样本内）")


if __name__ == "__main__":
    main()
