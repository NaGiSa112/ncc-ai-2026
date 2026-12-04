#!/usr/bin/env bash
# DINOv2 ViT-S/14 @448，**折诚实（folds 0-4）**，120 轮，每 20 轮存一份 checkpoint。
#
# 为什么折诚实而不是合并数据
# ------------------------
# 合并数据（folds 0-5）里 fold 5 在训练集中 ⇒ 样本内 val_auc 只会单调上升，
# 无法判断哪个轮次真的好。今天 B3 的实测就是活证据：
#   8 轮 0.8886 / 12 轮 0.9193 / 16 轮 0.9386 / 20 轮 0.9618（样本内单调升）
#   但官方 valid：−0.0049 / 0（最优）/ −0.0070 / −0.0050
# ⇒ 训 folds 0-4，fold 5 才是真留出，120 轮的曲线才有判读价值。
#
# 为什么每 20 轮存一份
# ------------------
# 若 120 轮本身就过拟合，只留 last.pt 就白跑了。存 e020/e040/…/e120，
# 训完可以在这 6 个点上分别评估，看曲线什么时候转头。
# （训练器的周期存盘由 CXR_SAVE_EVERY 控制，需 train.py 已打补丁）
#
# 预期
# ----
# 30,344 图 ⇒ 1,897 步/轮；实测 0.070 s/步 ⇒ ~2.2 分钟/轮 + 验证 ~0.45 分钟
# ⇒ 120 轮 ≈ 5.2 小时。18:30 起 → 约 00:45 完成，离 08:00 还有 7 小时余量。
#
# 止损线（看 fold 5 的样本内 val_auc，此处它是**干净留出**，可以看）
# ----------------------------------------------------------------
#   第 30 轮 < 0.86 或 第 60 轮 < 0.88 ⇒ 不可能追上 0.90+，建议中止
set -uo pipefail

ROOT="${CXR_ROOT:-/root/grid}"
export CXR_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src_guosai:$ROOT/src:${PYTHONPATH:-}"
export CXR_DATA="${CXR_DATA:-$ROOT/merged}"
export CXR_CACHE="${CXR_CACHE:-$ROOT/cache_merged512}"
export CXR_ROOT_DIR="$ROOT"
export CXR_TIMM_IMG_SIZE=448
export CXR_SAVE_EVERY=20
export PYTHONIOENCODING=utf-8
export TORCH_HOME=/root/.cache/torch

PY="${PY:-/root/miniconda3/bin/python3}"
TAG=dino_s14_e120_fh
OUT="$ROOT/runs/$TAG"
LOG="$ROOT/log/$TAG.log"
mkdir -p "$ROOT/log" "$OUT"

echo "=== 预检 ==="
W="$ROOT/.pretrained/timm/vit_small_patch14_dinov2.lvd142m.safetensors"
[ -f "$W" ] && echo "  权重 OK $(stat -c %s "$W") 字节" || { echo "  权重缺失"; exit 1; }
[ -f "$ROOT/cache_merged512/train_512.npy" ] && echo "  缓存 OK" || { echo "  缓存缺失"; exit 1; }
grep -q "CXR_SAVE_EVERY" "$ROOT/src_guosai/cxr/train.py" && echo "  周期存盘 OK" \
  || { echo "  train.py 未打周期存盘补丁"; exit 1; }

echo "=== 启动 $TAG（折诚实 0-4，120 轮，每 20 轮存点）==="
"$PY" -X utf8 -u -m cxr.train --out-dir "$OUT" \
  --cache-size 512 \
  --lr-backbone 0.0001 --lr-head 0.001 \
  --weight-decay 0.1 --warmup-epochs 2.0 \
  --label-smooth 0.03 --mixup 0.2 --cutmix 0.2 \
  --ema 0.0 --amp bf16 \
  --patient-smooth 0.3 --head-type lse --lse-alpha 0.25 --lse-tau 1.0 \
  --rot-deg 7.0 --scale-min 0.75 --rbc-prob 0.25 --erase-prob 0.25 \
  --workers 2 --distill-weight 0.0 \
  --fold-csv merged/folds_merged.csv --valid-fold 5 --train-folds 0,1,2,3,4 \
  --arch "timm:vit_small_patch14_dinov2.lvd142m" --img-size 448 \
  --batch-size 16 --drop-path 0.15 --seed 42 --epochs 120 \
  > "$LOG" 2>&1

rc=$?
echo "rc=$rc"
ls -la "$OUT" | head -12
tail -5 "$LOG"
