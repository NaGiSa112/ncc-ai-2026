"""并行训练网格：一次定义，任一台机器按分配跑。

设计原则
--------
1. **每条只改一个东西**，其余配方与现有基线（`guosai_448_s42`）完全一致
2. 全部用合并数据 43,445 图、folds 0-5、12 轮（除显式标注的轮次实验）
3. 输出目录统一 `runs/<id>`，训完立刻能在本地用 quick_select 评估

为什么现在能铺网格
------------------
云上开了两台 RTX 4080 SUPER 32 GB（128 核），加本地 4090D 共 3 台训练机，
预算 240+500 GPU 小时 ⇒ 瓶颈从"算力"变成"评估与整合"。

用法
----
    python tools/grid_runs.py --list                     # 看全部任务
    python tools/grid_runs.py --run A1,B1               # 在本机跑指定任务
    python tools/grid_runs.py --assign cloudA           # 跑该机器的分配
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.environ.get("CXR_GRID_ROOT") or r"E:\挑战赛"
PY = sys.executable
LOG = os.path.join(ROOT, "runs", "grid.log")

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
          "--valid-fold", "5", "--train-folds", "0,1,2,3,4,5"]

# id: (说明, 覆盖参数, 是否用 timm 本地权重)
RUNS = {
    # ---- 轴 A：骨干筛查（找有真实容量的异构成员）----
    "A1": ("convnext_small @448（50M, in22k→in1k）", [
        "--arch", "timm:convnext_small.fb_in22k_ft_in1k", "--img-size", "448",
        "--batch-size", "16", "--epochs", "12", "--drop-path", "0.15",
        "--seed", "42"]),
    "A2": ("convnext_base @448（89M, in22k→in1k）", [
        "--arch", "timm:convnext_base.fb_in22k_ft_in1k", "--img-size", "448",
        "--batch-size", "12", "--epochs", "12", "--drop-path", "0.20",
        "--seed", "42"]),
    "A3": ("ViT-B/14 DINOv2 @336（86M, 自监督 LVD-142M）", [
        "--arch", "timm:vit_base_patch14_dinov2.lvd142m", "--img-size", "336",
        "--batch-size", "12", "--epochs", "12", "--drop-path", "0.15",
        "--seed", "42"]),
    "A4": ("ViT-S/14 DINOv2 @336（22M, 自监督）", [
        "--arch", "timm:vit_small_patch14_dinov2.lvd142m", "--img-size", "336",
        "--batch-size", "16", "--epochs", "12", "--drop-path", "0.10",
        "--seed", "42"]),

    # ---- 轴 B：配方（在我们最好的 Tiny@448 上，每条只改一项）----
    "B1": ("Tiny@448 + EMA 0.9995（从未试过）", [
        "--arch", "convnext_tiny", "--img-size", "448", "--batch-size", "16",
        "--epochs", "12", "--drop-path", "0.15", "--ema", "0.9995", "--seed", "42"]),
    "B2": ("Tiny@448 + 16 轮（轮次不足？）", [
        "--arch", "convnext_tiny", "--img-size", "448", "--batch-size", "16",
        "--epochs", "16", "--drop-path", "0.15", "--seed", "42"]),
    "B3": ("Tiny@448 + drop_path 0.25（更强正则）", [
        "--arch", "convnext_tiny", "--img-size", "448", "--batch-size", "16",
        "--epochs", "12", "--drop-path", "0.25", "--seed", "42"]),
    "B4": ("Tiny@448 + EMA 0.9995 + 16 轮（组合）", [
        "--arch", "convnext_tiny", "--img-size", "448", "--batch-size", "16",
        "--epochs", "16", "--drop-path", "0.15", "--ema", "0.9995", "--seed", "42"]),

    # ---- 轴 C：B3 多样性（B3 现在占集成的 50%）----
    "C1": ("B3@384 seed43（B3 双 seed 平均）", [
        "--arch", "efficientnet_b3", "--img-size", "384", "--batch-size", "12",
        "--epochs", "12", "--drop-path", "0.10", "--seed", "43"]),
    "C2": ("B3@384 + EMA 0.9995", [
        "--arch", "efficientnet_b3", "--img-size", "384", "--batch-size", "12",
        "--epochs", "12", "--drop-path", "0.10", "--ema", "0.9995", "--seed", "42"]),
}

# 三台机器的分配（本地 4090D 还在跑 DINOv3，训完后接手）
# 本地 GPU 先空出来 ⇒ 把最高价值的三条放本地；云端数据到位后接手其余
ASSIGN = {
    # 实测：convnext_small 0.112 s/步、ViT-B 0.078 s/步 ⇒ 每轮 5 分钟左右，12 轮约 1 小时
    # 本地（4090D）：A1 A3 A4 B1；两台云机不重复本地任务
    "local":  ["A1", "A3", "A4", "B1"],
    "cloudA": ["A2", "C1", "B2"],   # 只有 A2 需要 timm 权重（convnext_base）
    "cloudB": ["B3", "C2", "B4"],   # 全部 torchvision 骨干，不需要 timm 权重
}


def log(m: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    try:
        os.makedirs(os.path.dirname(LOG), exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def env_for(size: str) -> dict:
    e = dict(os.environ)
    e["PYTHONPATH"] = os.pathsep.join([os.path.join(ROOT, ".pylibs"),
                                       os.path.join(ROOT, "src_guosai")])
    e["CXR_DATA"] = os.path.join(ROOT, "merged")
    e["CXR_EXTRA_ROOTS"] = ";".join([os.path.join(ROOT, "cxr_first")])
    e["CXR_CACHE"] = os.path.join(ROOT, "cache_merged512")
    e["CXR_ROOT_DIR"] = ROOT
    e["CXR_TIMM_WEIGHTS"] = os.path.join(ROOT, ".pretrained", "timm")
    e["CXR_TIMM_IMG_SIZE"] = size
    e["PYTHONIOENCODING"] = "utf-8"
    e["CUDA_VISIBLE_DEVICES"] = os.environ.get("CXR_GPU", "0")
    return e


def run_one(rid: str) -> dict:
    note, extra = RUNS[rid]
    out_dir = os.path.join(ROOT, "runs", f"grid_{rid}")
    size = "448"
    for i, a in enumerate(extra):
        if a == "--img-size":
            size = extra[i + 1]
    cmd = [PY, "-X", "utf8", "-u", "-m", "cxr.train",
           "--out-dir", out_dir] + COMMON + extra
    log(f"▶ {rid} {note}")
    t0 = time.time()
    with open(os.path.join(ROOT, "runs", f"grid_{rid}.log"), "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, env=env_for(size), stdout=lf, stderr=subprocess.STDOUT)
    dt = (time.time() - t0) / 60
    info = {"id": rid, "note": note, "rc": p.returncode, "minutes": round(dt, 1)}
    h = os.path.join(out_dir, "history.json")
    if os.path.exists(h):
        hist = json.load(open(h, encoding="utf-8"))["history"]
        aucs = [r.get("val_auc") or 0 for r in hist]
        info.update({"epochs": len(hist), "last_val_auc": aucs[-1],
                     "best_val_auc": max(aucs), "best_epoch": aucs.index(max(aucs)) + 1})
    log(f"{'✅' if p.returncode == 0 else '❌'} {rid} rc={p.returncode} {dt:.1f} 分钟"
        + (f" 末轮 {info['last_val_auc']:.4f} 最优 e{info['best_epoch']}" if info.get("last_val_auc") else ""))
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", default="")
    ap.add_argument("--assign", default="")
    args = ap.parse_args()

    if args.list:
        for k, (note, extra) in RUNS.items():
            who = [a for a, ids in ASSIGN.items() if k in ids]
            print(f"  {k:<3} {note:<46} 分配: {','.join(who) or '-'}")
        return

    ids = []
    if args.run:
        ids = [x.strip() for x in args.run.split(",") if x.strip()]
    elif args.assign:
        ids = ASSIGN.get(args.assign, [])
    if not ids:
        raise SystemExit("用法: --list | --run A1,B1 | --assign cloudA")

    log(f"=== 网格启动，本机任务: {ids} ===")
    res = []
    for rid in ids:
        if rid not in RUNS:
            log(f"⚠️ 未知任务 {rid}")
            continue
        # 单条任务失败绝不能中断后面的任务：run_one 已捕获子进程 rc，
        # 这里再兜住「启动即异常」的情况，并让结果落盘本身也成为非致命操作。
        try:
            info = run_one(rid)
        except Exception as e:
            log(f"❌ {rid} 启动异常: {type(e).__name__}: {e}")
            continue
        res.append(info)
        out = os.path.join(ROOT, "reports", "grid_results.json")
        try:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            old = {}
            if os.path.exists(out):
                try:
                    old = json.load(open(out, encoding="utf-8"))
                except Exception:
                    old = {}
            old[rid] = info
            with open(out, "w", encoding="utf-8") as f:
                json.dump(old, f, ensure_ascii=False, indent=1)
        except Exception as e:
            log(f"⚠️ 结果落盘失败（不影响后续任务）: {type(e).__name__}: {e}")
    log("=== 网格完成 ===")


if __name__ == "__main__":
    main()
