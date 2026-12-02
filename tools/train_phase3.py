"""第三阶段训练：合并数据重训 B3（异构成员）+ 更短轮次的对照。

为什么训 B3
-----------
队友文档实测：他们的 v21（B3）在**合并数据重训**后单模型主指标 **0.6097**，
与 RepViT 异构融合后到 **0.6168（+0.0071）**。
而我们的 `donor_v21` 是**旧数据版**，单独只有 **0.5807**，权重一加就掉分
（50% → 0.5981、70% → 0.5915）。
⇒ 训练一个**合并数据版 B3** 是当前性价比最高的动作：异构多样性 + 数据红利同时拿。

同时验证队友的第 4 条结论「过早见顶」
--------------------------------------
他们两次都是 e9/12、e4/20 见顶，建议把 epoch 压到 6–8。
我们也一直固定 12 轮取末轮。这里加一臂 **8 轮**，直接对照。

队列
----
  S1  B3 @384  合并数据 12 轮 seed42     ~70 分钟（异构成员）
  S2  Tiny@448 合并数据 **8 轮** seed42  ~40 分钟（对照"轮次过多"）

    python tools/train_phase3.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
LOG = os.path.join(ROOT, "runs", "phase3.log")
OUT = os.path.join(ROOT, "reports", "第三阶段训练.json")
FOLDS = os.path.join(ROOT, "merged", "folds_merged.csv")
CACHE = os.path.join(ROOT, "cache_merged512")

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
          "--fold-csv", FOLDS, "--valid-fold", "5", "--train-folds", "0,1,2,3,4,5"]

QUEUE = [
    ("S1", "guosai_b3_merged", "B3@384 合并数据 12 轮 seed42",
     ["--arch", "efficientnet_b3", "--img-size", "384", "--batch-size", "12",
      "--epochs", "12", "--drop-path", "0.10", "--seed", "42"]),
    ("S2", "guosai_448_e8", "Tiny@448 合并数据 8 轮 seed42（对照轮次过多）",
     ["--arch", "convnext_tiny", "--img-size", "448", "--batch-size", "16",
      "--epochs", "8", "--drop-path", "0.15", "--seed", "42"]),
]

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def log(m: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait_prev(timeout_h: float = 8.0) -> None:
    """等 in12k 队列结束。"""
    t0 = time.time()
    while time.time() - t0 < timeout_h * 3600:
        p = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
                            "Where-Object { $_.CommandLine -like '*train_in12k_queue*' } | "
                            "Measure-Object).Count"], capture_output=True, text=True)
        try:
            n = int((p.stdout or "0").strip().splitlines()[-1])
        except Exception:
            n = 0
        if n == 0:
            log("前序训练已结束，开始第三阶段")
            return
        log(f"等待 in12k 队列…（{n} 个进程）")
        time.sleep(300)
    log("等待超时，仍开始")


def run_one(tag, name, note, extra) -> dict:
    out_dir = os.path.join(ROOT, "runs", name)
    cmd = [PY, "-X", "utf8", "-u", "-m", "cxr.train", "--out-dir", out_dir] + COMMON + extra
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(ROOT, ".pylibs") + os.pathsep + os.path.join(ROOT, "src_guosai")
    env["CXR_DATA"] = os.path.join(ROOT, "merged")
    env["CXR_EXTRA_ROOTS"] = ";".join([os.path.join(ROOT, "cxr_first"),
                                      os.path.join(ROOT, "国赛数据", "人工智能_决赛")])
    env["CXR_CACHE"] = CACHE
    env["CXR_ROOT_DIR"] = ROOT
    env["PYTHONIOENCODING"] = "utf-8"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    log(f"▶ {tag} {note}")
    t0 = time.time()
    with open(os.path.join(ROOT, "runs", f"{name}.log"), "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60
    info = {"rc": p.returncode, "minutes": round(dt, 1), "note": note, "out_dir": out_dir}
    hist = os.path.join(out_dir, "history.json")
    if os.path.exists(hist):
        h = json.load(open(hist, encoding="utf-8"))["history"]
        info["epochs"] = len(h)
        info["last_val_auc"] = h[-1].get("val_auc")
        info["best_val_auc"] = max((r.get("val_auc") or 0) for r in h)
        info["best_epoch"] = max(range(len(h)), key=lambda i: h[i].get("val_auc") or 0) + 1
    log(f"{'✅' if p.returncode == 0 else '❌'} {tag} rc={p.returncode} {dt:.1f} 分钟"
        + (f" 末轮 {info['last_val_auc']:.4f} 最优 e{info['best_epoch']} {info['best_val_auc']:.4f}"
           if info.get("last_val_auc") else ""))
    return info


def main() -> None:
    log("=== 第三阶段启动 ===")
    wait_prev()
    res = {"queue": [], "note": "B3 合并重训（异构成员）+ 8 轮对照"}
    for tag, name, note, extra in QUEUE:
        res["queue"].append({tag: run_one(tag, name, note, extra)})
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("=== 第三阶段完成 ===")


if __name__ == "__main__":
    main()
