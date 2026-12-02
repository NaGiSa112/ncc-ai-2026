"""队友 A / B 一键并行训练脚本（8 GB 显存安全档）。

这个脚本做什么
--------------
把「从原始数据到可交付权重」压成一条命令，队友不需要理解我们的代码：

    1. preflight   检查 python / torch / CUDA / 显存 / 原始数据布局 / 折表
    2. merged      把旧数据与国赛新增数据的 train.csv 合并成一份（按 Dicom_id 去重）
    3. cache       生成 512 尺寸的 memmap 缓存（训练只读缓存，不读原图）
    4. train       按角色跑分配的训练任务，**显存不足时自动减半重试**
    5. verify      打印每个权重的 SHA-256 / 体积 / 可加载性，写 manifest.json

角色分工（与 docs/58 一致）
--------------------------
    A  主力线：EfficientNet-B3@384  seed 43 → seed 44      （B3 在集成里占 50% 权重）
    B  异构线：RepViT-M0.9@448 seed 43 → MobileViTv2-100@448 seed 43
               → ConvNeXt-Tiny@448 seed 45（有余力才跑）

用法
----
    python tools/ab/oneclick.py A --old-root D:/data/old --new-root D:/data/new
    python tools/ab/oneclick.py B --old-root D:/data/old --new-root D:/data/new

    # 只跑其中一个任务
    python tools/ab/oneclick.py A ... --only b3_s43
    # 缓存已经建过，跳过
    python tools/ab/oneclick.py A ... --skip-cache
    # 显存特别紧张（<6 GB），强制再减半
    python tools/ab/oneclick.py A ... --batch-scale 0.5

硬约束（规则与本项目约定，勿改）
--------------------------------
  * 只用赛方数据；不得引入任何外部数据集（含医学与非医学）
  * 预训练只允许通用自然图像/文本模型；禁止医学预训练；禁止 gated 模型
  * 每个子模型的早停/选模样本不得参与该子模型参数更新
    ⇒ 本项目固定 12 轮、**只使用 last.pt**，永远不要用 best.pt 做任何选择
  * 不要用 old_valid / new_valid 做任何调参 —— 那是全队公共标尺
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

# ----------------------------------------------------------------------------
# 配方：与 E:\挑战赛 主线的 config.json 逐项对齐，唯一允许的偏离是 batch-size
# （8 GB 显存放不下主线的 12/16）与 amp（是否支持 bf16 取决于显卡代）。
# ----------------------------------------------------------------------------
COMMON = [
    "--cache-size", "512",
    "--epochs", "12",
    "--lr-backbone", "0.0001",
    "--lr-head", "0.001",
    "--weight-decay", "0.1",
    "--warmup-epochs", "2.0",
    "--label-smooth", "0.03",
    "--mixup", "0.2",
    "--cutmix", "0.2",
    "--ema", "0.0",
    "--patient-smooth", "0.3",
    "--head-type", "lse",
    "--lse-alpha", "0.25",
    "--lse-tau", "1.0",
    "--rot-deg", "7.0",
    "--scale-min", "0.75",
    "--rbc-prob", "0.25",
    "--erase-prob", "0.25",
    "--distill-weight", "0.0",
    "--valid-fold", "5",
    "--train-folds", "0,1,2,3,4,5",
]

# tag, 输出目录名, 说明, batch(8GB 基准), 额外参数
ROLES = {
    "A": [
        ("b3_s43", "ab_b3_s43", "EfficientNet-B3@384 合并数据 seed43", 8,
         ["--arch", "efficientnet_b3", "--img-size", "384",
          "--drop-path", "0.1", "--seed", "43"]),
        ("b3_s44", "ab_b3_s44", "EfficientNet-B3@384 合并数据 seed44", 8,
         ["--arch", "efficientnet_b3", "--img-size", "384",
          "--drop-path", "0.1", "--seed", "44"]),
    ],
    "B": [
        ("repvit_s43", "ab_repvit_m09_s43", "RepViT-M0.9@448 seed43（MIT，4.7M）", 16,
         ["--arch", "timm:repvit_m0_9.dist_300e_in1k", "--img-size", "448",
          "--drop-path", "0.10", "--seed", "43"]),
        ("mvitv2_s43", "ab_mobilevitv2_100_s43", "MobileViTv2-100@448 seed43（4.4M）", 16,
         ["--arch", "timm:mobilevitv2_100.cvnets_in1k", "--img-size", "448",
          "--drop-path", "0.10", "--seed", "43"]),
        ("tiny448_s45", "ab_tiny448_s45", "ConvNeXt-Tiny@448 合并数据 seed45", 8,
         ["--arch", "convnext_tiny", "--img-size", "448",
          "--drop-path", "0.15", "--seed", "45"]),
    ],
}

OOM_MARKS = ("out of memory", "CUDA error: out of memory", "OutOfMemoryError")

# 与主线环境对齐的关键版本（见 requirements-ab.txt）。只警告不阻断：
# 强行 die 会让「timm 差一个补丁号」这种无关紧要的漂移卡死队友，
# 但 timm 的大版本漂移会改变 arch id 与初始权重对应关系，必须让人看见。
EXPECTED_VERSIONS = {
    "torch": "2.9.1",
    "torchvision": "0.24.1",
    "timm": "1.0.30",
    "numpy": "2.5.4",
    "pandas": "3.0.1",
    "PIL": "13.0.0",
}


def installed_versions() -> dict:
    out = {}
    for name in EXPECTED_VERSIONS:
        try:
            m = __import__(name)
            out[name] = getattr(m, "__version__", "?")
        except Exception:                                       # noqa: BLE001
            out[name] = "缺失"
    return out


def check_versions() -> None:
    got = installed_versions()
    bad = []
    for name, want in EXPECTED_VERSIONS.items():
        have = got.get(name, "缺失")
        if have == "缺失":
            bad.append(f"{name} 未安装（需要 {want}）")
            continue
        if have.split("+")[0] != want:
            mood = "⚠️ " if have.split(".")[0] != want.split(".")[0] else "·  "
            bad.append(f"{mood}{name} {have}（主线 {want}）")
    if bad:
        log("版本与主线不一致：")
        for b in bad:
            log(f"      {b}")
        log("     → 小版本漂移通常无碍；**timm 大版本差异会影响 arch 与初始权重，务必告知我们**")



def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def die(msg: str, hint: str = "") -> None:
    print(f"\n❌ {msg}", flush=True)
    if hint:
        print(f"   → {hint}", flush=True)
    sys.exit(1)


# ----------------------------------------------------------------------------
# 1. preflight
# ----------------------------------------------------------------------------
def preflight(repo: str, old_root: str, new_root: str) -> str:
    log("=== 1/5 preflight ===")
    log(f"python  {sys.version.split()[0]}  ({sys.executable})")

    try:
        import torch
    except Exception as exc:                                    # noqa: BLE001
        die(f"import torch 失败: {exc}", "请先 pip install torch torchvision（CUDA 版）")
    if not torch.cuda.is_available():
        die("CUDA 不可用", "确认装了 CUDA 版 torch，且驱动正常")

    name = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    cap = torch.cuda.get_device_capability(0)
    log(f"GPU     {name}  {total:.1f} GB  capability {cap[0]}.{cap[1]}")
    if total < 6.5:
        log("⚠️  显存 < 6.5 GB，本脚本会自动降 batch；若仍 OOM 请加 --batch-scale 0.5")

    try:
        import timm                                                  # noqa: F401
        log(f"timm    {timm.__version__}")
    except Exception:                                              # noqa: BLE001
        die("import timm 失败", "pip install -r requirements-ab.txt")

    check_versions()

    # amp：Ampere 及以上用 bf16（与主线一致），否则退回 fp16
    amp = "bf16" if cap[0] >= 8 else "fp16"
    log(f"amp     {amp}（主线用 bf16；非 Ampere 卡上 bf16 会慢或不被支持）")

    for tag, root in (("old", old_root), ("new", new_root)):
        csv = os.path.join(root, "train.csv")
        if not os.path.exists(csv):
            die(f"找不到 {csv}", f"--{tag}-root 要指向含 train.csv 与 train/ 目录的数据根")
        log(f"{tag:>3} 根  {root}")

    fold_csv = os.path.join(repo, "data", "folds_merged.csv")
    if not os.path.exists(fold_csv):
        die(f"找不到折表 {fold_csv}", "请确认分支正确（国赛方案-队友 分支带这张表）")
    log(f"折表    {fold_csv}")
    return amp


# ----------------------------------------------------------------------------
# 2. merged metadata
# ----------------------------------------------------------------------------
def prepare_merged(repo: str, work: str, old_root: str, new_root: str) -> str:
    log("=== 2/5 合并元数据 ===")
    import pandas as pd

    merged = os.path.join(work, "merged")
    os.makedirs(merged, exist_ok=True)
    out_csv = os.path.join(merged, "train.csv")
    if os.path.exists(out_csv):
        n = len(pd.read_csv(out_csv))
        log(f"已存在，跳过（{n} 行）-> {out_csv}")
        return merged

    old = pd.read_csv(os.path.join(old_root, "train.csv"), dtype=str)
    new = pd.read_csv(os.path.join(new_root, "train.csv"), dtype=str)
    both = pd.concat([old, new], ignore_index=True)
    before = len(both)
    both = both.drop_duplicates("Dicom_id").reset_index(drop=True)
    both.to_csv(out_csv, index=False, encoding="utf-8")
    log(f"旧 {len(old)} + 新 {len(new)} = {before} 行，去重后 {len(both)} 行")
    log(f"studies {both.Study_id.nunique()}  → {out_csv}")

    src_valid = os.path.join(old_root, "valid.csv")
    if os.path.exists(src_valid):
        shutil.copy2(src_valid, os.path.join(merged, "valid.csv"))
        log("已复制旧 valid.csv（仅供路径回退，不参与训练）")
    return merged


# ----------------------------------------------------------------------------
# 3. cache
# ----------------------------------------------------------------------------
def build_cache(repo: str, work: str, merged: str, old_root: str, new_root: str,
                sizes: str, workers: int, py_env: dict) -> str:
    log("=== 3/5 构建缓存 ===")
    cache_dir = os.path.join(work, "cache_merged512")
    npy = os.path.join(cache_dir, f"train_{sizes.split(',')[0]}.npy")
    if os.path.exists(npy):
        log(f"缓存已存在，跳过 -> {npy}")
        return cache_dir

    env = dict(py_env)
    env["CXR_DATA"] = merged
    env["CXR_CACHE"] = cache_dir
    env["CXR_EXTRA_ROOTS"] = os.pathsep.join([old_root, new_root])
    cmd = [sys.executable, "-X", "utf8", "-u", os.path.join(repo, "src", "build_cache.py"),
           "--sizes", sizes, "--splits", "train", "--workers", str(workers)]
    log(" ".join(cmd))
    t0 = time.time()
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        die(f"建缓存失败 rc={rc}", "常见原因：原始图路径不对（--old-root/--new-root 指错）")
    log(f"缓存完成，用时 {(time.time() - t0) / 60:.1f} 分钟 -> {cache_dir}")
    return cache_dir


# ----------------------------------------------------------------------------
# 4. train
# ----------------------------------------------------------------------------
def run_train(repo: str, work: str, merged: str, cache_dir: str,
              old_root: str, new_root: str, tag: str, name: str, note: str,
              batch: int, extra: list[str], amp: str, workers: int,
              py_env: dict) -> dict:
    out_dir = os.path.join(work, "runs", name)
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "last.pt")):
        log(f"[skip] {tag} 已有 last.pt -> {out_dir}")
        return {"tag": tag, "skipped": True, "out_dir": out_dir}

    env = dict(py_env)
    env["CXR_DATA"] = merged
    env["CXR_CACHE"] = cache_dir
    env["CXR_EXTRA_ROOTS"] = os.pathsep.join([old_root, new_root])
    env["CXR_ROOT_DIR"] = work
    timm_dir = os.path.join(repo, ".pretrained", "timm")
    if os.path.isdir(timm_dir):
        env["CXR_TIMM_WEIGHTS"] = timm_dir

    fold_csv = os.path.join(repo, "data", "folds_merged.csv")
    base = [sys.executable, "-X", "utf8", "-u", "-m", "cxr.train",
            "--out-dir", out_dir, "--amp", amp, "--workers", str(workers),
            "--fold-csv", fold_csv] + COMMON + extra

    for attempt in range(3):
        b = max(2, int(batch / (2 ** attempt)))
        cmd = base + ["--batch-size", str(b)]
        log_file = os.path.join(work, "runs", f"{name}.log")
        log(f"▶ {tag} {note}  batch={b}  amp={amp}  （第 {attempt + 1} 次尝试）")
        t0 = time.time()
        with open(log_file, "w", encoding="utf-8") as lf:
            p = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60

        if p.returncode == 0:
            info = {"tag": tag, "rc": 0, "minutes": round(dt, 1), "batch": b,
                    "note": note, "out_dir": out_dir}
            info.update(read_history(out_dir))
            log(f"✅ {tag} 完成 {dt:.1f} 分钟  batch={b}"
                + (f"  末轮 val_auc {info['last_val_auc']:.4f}" if info.get("last_val_auc") else ""))
            return info

        tail = tail_text(log_file)
        if any(m.lower() in tail.lower() for m in OOM_MARKS) and attempt < 2:
            log(f"⚠️ {tag} 显存不足，batch 减半重试")
            continue
        log(f"❌ {tag} 失败 rc={p.returncode}，详见 {log_file}")
        return {"tag": tag, "rc": p.returncode, "minutes": round(dt, 1),
                "batch": b, "note": note, "out_dir": out_dir, "tail": tail[-1200:]}


def read_history(out_dir: str) -> dict:
    hist = os.path.join(out_dir, "history.json")
    if not os.path.exists(hist):
        return {}
    try:
        h = json.load(open(hist, encoding="utf-8"))["history"]
        return {"epochs": len(h),
                "last_val_auc": h[-1].get("val_auc"),
                # 仅作健康度参考；fold5 参与了训练，这个数是样本内指标
                "best_val_auc_in_sample": max((r.get("val_auc") or 0) for r in h)}
    except Exception:                                          # noqa: BLE001
        return {}


def tail_text(path: str, n: int = 4000) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()[-n:]
    except Exception:                                          # noqa: BLE001
        return ""


# ----------------------------------------------------------------------------
# 5. verify + manifest
# ----------------------------------------------------------------------------
def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(repo: str, work: str, results: list[dict]) -> dict:
    log("=== 5/5 校验与清单 ===")
    rows = []
    for r in results:
        if r.get("skipped") or r.get("rc") not in (0, None):
            last = os.path.join(r["out_dir"], "last.pt")
            if not os.path.exists(last):
                continue
        last = os.path.join(r["out_dir"], "last.pt")
        if not os.path.exists(last):
            log(f"[缺] {r['tag']}: 没有 last.pt")
            continue
        size_mb = os.path.getsize(last) / 1024 ** 2
        digest = sha256(last)
        loadable = False
        try:
            import torch
            sd = torch.load(last, map_location="cpu")
            loadable = isinstance(sd, dict)
        except Exception as exc:                               # noqa: BLE001
            log(f"[警告] {r['tag']} 加载失败: {exc}")
        rows.append({"tag": r["tag"], "file": os.path.basename(last),
                     "path": last, "size_mb": round(size_mb, 2),
                     "sha256": digest, "loadable": loadable,
                     "batch": r.get("batch"), "minutes": r.get("minutes"),
                     "law": "仅 last.pt 可用；best.pt 未使用（fold5 在训练集内）"})
        log(f"  {r['tag']:<14} {size_mb:7.2f} MB  {digest[:16]}…  loadable={loadable}")

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version.split()[0],
        "versions": installed_versions(),
        "work_dir": work,
        "recipe_note": "12 epochs, last.pt only, fold5 in train; no external data; "
                       "general-domain ImageNet pretrained init only",
        "weights": rows,
    }
    dst = os.path.join(work, "manifest.json")
    json.dump(manifest, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"[wrote] {dst}")
    log("把整个 work 目录（或至少 runs/ 与 manifest.json）回传，我们这边负责评估与入包。")
    return manifest


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="队友 A/B 一键并行训练")
    ap.add_argument("role", choices=["A", "B"])
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))), help="仓库根目录（默认自动推断）")
    ap.add_argument("--old-root", required=True, help="旧数据根（含 train.csv 与 train/）")
    ap.add_argument("--new-root", required=True, help="国赛新增数据根（同上）")
    ap.add_argument("--work", default="", help="工作目录，默认 <repo>/../ab_work")
    ap.add_argument("--cache-size", default="512")
    ap.add_argument("--cache-workers", type=int, default=8)
    ap.add_argument("--batch-scale", type=float, default=1.0,
                    help="batch 统一缩放；<6GB 显存建议 0.5")
    ap.add_argument("--only", default="", help="只跑指定 tag，逗号分隔")
    ap.add_argument("--skip-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers")
    args = ap.parse_args()

    repo = os.path.abspath(args.repo)
    work = os.path.abspath(args.work or os.path.join(repo, "..", "ab_work"))
    os.makedirs(os.path.join(work, "runs"), exist_ok=True)

    print("=" * 74)
    print(f"  队友 {args.role} 一键训练   repo={repo}")
    print(f"  work={work}")
    print("=" * 74)

    amp = preflight(repo, args.old_root, args.new_root)
    merged = prepare_merged(repo, work, args.old_root, args.new_root)

    py_env = dict(os.environ)
    py_env["PYTHONPATH"] = os.pathsep.join(
        [os.path.join(repo, "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p])
    py_env["PYTHONIOENCODING"] = "utf-8"
    py_env["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    if args.skip_cache:
        cache_dir = os.path.join(work, "cache_merged512")
        log("=== 3/5 构建缓存 ===\n跳过（--skip-cache）")
    else:
        cache_dir = build_cache(repo, work, merged, args.old_root, args.new_root,
                                args.cache_size, args.cache_workers, py_env)

    only = {t.strip() for t in args.only.split(",") if t.strip()}
    results = []
    log("=== 4/5 训练 ===")
    for tag, name, note, batch, extra in ROLES[args.role]:
        if only and tag not in only:
            continue
        b = max(2, int(round(batch * args.batch_scale)))
        results.append(run_train(repo, work, merged, cache_dir, args.old_root,
                                 args.new_root, tag, name, note, b, extra,
                                 amp, args.workers, py_env))

    ok = [r for r in results if r.get("rc") == 0 or r.get("skipped")]
    print("\n" + "=" * 74)
    log(f"完成 {len(ok)}/{len(results)} 个任务")
    manifest = verify(repo, work, results)
    print("=" * 74)
    print(f"\n回传：{work}")
    print(f"      manifest.json + runs/*/last.pt + runs/*/history.json")
    print(f"      共 {len(manifest['weights'])} 个权重\n")


if __name__ == "__main__":
    main()
