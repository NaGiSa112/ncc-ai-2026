"""异构骨干训练队列（NC / 研究许可 + 自监督起点）。

背景
----
1. 规则口径更新：**NC 类许可可用**（需申报），gated 不接受，医学预训练仍禁止。
   ⇒ timm 里几族以前不敢用的权重现在可以试。
2. 队友实测**异构融合 +0.0071**，远超数据红利；而我们 3 个成员全是 ConvNeXt-Tiny，
   架构完全同质。

候选（均已验证可构建、可反向、权重已备到本地）
----------------------------------------------
  H1  timm:repvit_m0_9.dist_300e_in1k   4.7M  MIT      队友单模型 0.6056，最便宜的一档
  H2  timm:mobilevitv2_100.cvnets_in1k  4.4M  Apple    混合架构（卷积 + 轻量注意力）
  H3  timm:convnext_tiny.dinov3_lvd1689m 27.8M DINOv3  同架构、**自监督**起点（LVD-1689M 通用图）

**注意 H3 的许可**：`dinov3-license` 不是标准 OSI 许可，方案文档里把它列为「gated /
不接受」。这里**先训练、先看效果**，是否入包由许可判断决定 —— 若不可用，换成
`convnext_tiny.fb_in22k_ft_in1k`（Apache/MIT，且我们已有该权重）。

配方与现有 Tiny/B3 一致，唯一变量是骨干与起点。

    python tools/train_hetero_queue.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = r"E:\挑战赛"
PY = sys.executable
LOG = os.path.join(ROOT, "runs", "hetero_queue.log")
OUT = os.path.join(ROOT, "reports", "异构骨干训练.json")
FOLDS = os.path.join(ROOT, "merged", "folds_merged.csv")
CACHE = os.path.join(ROOT, "cache_merged512")

COMMON = ["--cache-size", "512", "--epochs", "12",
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
    ("H1", "guosai_repvit_m09", "RepViT-M0.9 @448（MIT，4.7M）",
     ["--arch", "timm:repvit_m0_9.dist_300e_in1k", "--img-size", "448",
      "--batch-size", "16", "--drop-path", "0.10", "--seed", "42"]),
    ("H2", "guosai_mobilevitv2_100", "MobileViTv2-100 @448（4.4M，混合架构）",
     ["--arch", "timm:mobilevitv2_100.cvnets_in1k", "--img-size", "448",
      "--batch-size", "16", "--drop-path", "0.10", "--seed", "42"]),
    ("H3", "guosai_dinov3_tiny", "ConvNeXt-Tiny DINOv3 @448（自监督起点，27.8M）",
     ["--arch", "timm:convnext_tiny.dinov3_lvd1689m", "--img-size", "448",
      "--batch-size", "16", "--drop-path", "0.15", "--seed", "42"]),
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
    env["CXR_TIMM_WEIGHTS"] = os.path.join(ROOT, ".pretrained", "timm")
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
        + (f" 末轮 {info['last_val_auc']:.4f} 最优 e{info['best_epoch']}" if info.get("last_val_auc") else ""))
    return info


def main() -> None:
    log("=== 异构骨干训练队列启动 ===")
    res = {"note": "NC/研究许可 + 自监督起点；配方同 Tiny，唯一变量是骨干", "queue": []}
    for tag, name, note, extra in QUEUE:
        res["queue"].append({tag: run_one(tag, name, note, extra)})
        json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("=== 队列完成 ===")


if __name__ == "__main__":
    main()
