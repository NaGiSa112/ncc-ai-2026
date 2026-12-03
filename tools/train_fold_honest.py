"""折诚实成员训练队列：为 fold 5 holdout 造尺子（R1 的方案）。

背景
----
评审 R1 指出：我们的评估集只有 **443 患者**，配对 MDE ≈ 0.0097；
而 fold 5 有 **5,771 患者**（13.0×），MDE 可降到 **0.0027**（√13 = 3.61 倍改善）。

关键观察：**后处理类假设（侧位权重/聚合/Gate）不需要模型质量，只需要"折诚实"成员**
（即训练时没见过 fold 5）。

现状（已核实）
--------------
| 成员 | train_folds | 对 fold 5 |
|---|---|---|
| `guosai_ctl42` | 0,1,2,3,4 | ✅ **诚实**，且它就是 Tiny@512 seed42（22/23 项超参与部署配方相同，只差 img_size 与折） |
| `guosai_448_s42` / `s43` / `guosai_new42` / `guosai_b3_merged` | 0,1,2,3,4,5 | ❌ 样本内 |

⇒ 补齐只需 **3 只**（ctl42 顶 Tiny@512 那格）：

| # | 模型 | 对应部署槽位 | 预计 |
|---|---|---|---|
| M1 | Tiny@448 seed42 | tiny448_s42 | ~42 min |
| M2 | Tiny@448 seed43 | tiny448_s43 | ~42 min |
| M3 | EfficientNet-B3@384 seed42 | b3_merged | ~94 min |
| M4 | **（已有）ctl42** = Tiny@512 seed42 | tiny512_s42 | 0 |

训练集 = folds 0-4 = **30,344 图**（比 43,445 少），所以每只比全量训练快约 30%。

限制（必须记录）
--------------
这套模型训于**旧数据 30,344 图**，而交付模型训于 43,445 图。
⇒ 它测的是「**方向**」（改动是否有益），不是「**幅度**」（在最终模型上值多少）。

    python tools/train_fold_honest.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
RUNS = os.path.join(ROOT, "runs")
LOG = os.path.join(RUNS, "fold_honest_queue.log")

JOBS = [
    ("fh_tiny448_s42", "Tiny@448 seed42（folds 0-4）", [
        "--arch", "convnext_tiny", "--img-size", "448", "--seed", "42",
        "--batch-size", "16", "--drop-path", "0.15"]),
    ("fh_tiny448_s43", "Tiny@448 seed43（folds 0-4）", [
        "--arch", "convnext_tiny", "--img-size", "448", "--seed", "43",
        "--batch-size", "16", "--drop-path", "0.15"]),
    ("fh_b3_384_s42", "EfficientNet-B3@384 seed42（folds 0-4）", [
        "--arch", "efficientnet_b3", "--img-size", "384", "--seed", "42",
        "--batch-size", "12", "--drop-path", "0.10"]),
]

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
          "--valid-fold", "5",
          # ↓ 唯一关键改动：只用 folds 0-4 训练 ⇒ 对 fold 5 诚实
          "--train-folds", "0,1,2,3,4",
          "--epochs", "12"]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(m: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, ".pylibs"),
                                         os.path.join(ROOT, "src_guosai")])
    env["CXR_DATA"] = os.path.join(ROOT, "merged")
    env["CXR_EXTRA_ROOTS"] = os.path.join(ROOT, "cxr_first")
    env["CXR_CACHE"] = os.path.join(ROOT, "cache_merged512")
    env["CXR_ROOT_DIR"] = ROOT
    env["PYTHONIOENCODING"] = "utf-8"

    log("=== 折诚实成员队列启动（为 fold 5 尺子）===")
    log("    训练集 folds 0-4 = 30,344 图；fold 5（8,000 study / 5,771 患者）留出")
    results = {}
    t_all = time.time()
    for tag, note, extra in JOBS:
        out = os.path.join(RUNS, tag)
        logf = os.path.join(RUNS, f"{tag}.log")
        log(f"▶ {tag}  {note}")
        t0 = time.time()
        cmd = [PY, "-X", "utf8", "-u", "-m", "cxr.train", "--out-dir", out] + COMMON + extra
        with open(logf, "w", encoding="utf-8") as lf:
            p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        info = {"tag": tag, "rc": p.returncode, "minutes": round(dt, 1)}
        h = os.path.join(out, "history.json")
        if os.path.exists(h):
            hist = json.load(open(h, encoding="utf-8"))["history"]
            a = [r.get("val_auc") or 0 for r in hist]
            info.update({"epochs": len(hist), "last_val_auc": a[-1] if a else None})
        results[tag] = info
        log(f"{'✅' if p.returncode == 0 else '❌'} {tag} rc={p.returncode} {dt:.1f} 分钟"
            + (f" 末轮(in-sample) {info['last_val_auc']:.4f}" if info.get("last_val_auc") else ""))
        json.dump(results, open(os.path.join(ROOT, "reports", "折诚实成员.json"),
                                "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"=== 队列完成，总耗时 {(time.time()-t_all)/60:.1f} 分钟 ===")
    log("    下一步：tools/eval_fold5_ruler.py —— 在 fold 5 上搭 4 成员集成并重验侧位权重")


if __name__ == "__main__":
    main()
