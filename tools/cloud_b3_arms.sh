#!/usr/bin/env bash
# 云端 B3 四臂：在 4080 SUPER 上跑（B3@384 12 轮 ≈ 57 min，本地要 135 min）
#
# 用法（在实例上）：
#   bash cloud_b3_arms.sh            # 全部四臂
#   bash cloud_b3_arms.sh 1          # 只跑第 1 臂
#
# 设计原则
# --------
# 1. **先自检再训练**：磁盘满/克隆不完整是最常见的失败原因，所以先验数据和缓存。
# 2. **全部训合并数据（folds 0-5）**：直接可交，不需要再训一遍。
# 3. **单变量**：每臂只改一处，其余与部署配方逐项一致。
# 4. **每臂一键**：失败就停在该臂，不连坐（上一臂的结果仍然可用）。

set -uo pipefail

ROOT="${CXR_ROOT:-/root/grid}"
export CXR_ROOT="$ROOT"
export PYTHONPATH="$ROOT/src_guosai:$ROOT/src:${PYTHONPATH:-}"
export CXR_DATA="${CXR_DATA:-$ROOT/merged}"
export CXR_CACHE="${CXR_CACHE:-$ROOT/cache_merged512}"
export CXR_ROOT_DIR="$ROOT"
export PYTHONIOENCODING=utf-8
export TORCH_HOME=/root/.cache/torch

PY="${PY:-python}"
LOG="$ROOT/log"

echo "=== 0) 自检 ==="
mkdir -p "$LOG" "$ROOT/runs"
$PY - <<'EOF'
import os, sys, json
root = os.environ["CXR_ROOT"]
data = os.environ["CXR_DATA"]
cache = os.environ["CXR_CACHE"]
ok = True
def chk(label, path, min_mb=0):
    global ok
    if not os.path.exists(path):
        print(f"  [MISS] {label}: {path}")
        ok = False
        return
    sz = os.path.getsize(path) if os.path.isfile(path) else sum(
        os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(path) for f in fs)
    mb = sz / 1e6
    flag = "OK  " if mb >= min_mb else "SMALL"
    if mb < min_mb:
        ok = False
    print(f"  [{flag}] {label}: {path}  {mb:.0f} MB (need >= {min_mb} MB)")

chk("train.csv", os.path.join(data, "train.csv"), 1)
chk("folds_merged.csv", os.path.join(data, "folds_merged.csv"), 0.1)
chk("cache train_512.npy", os.path.join(cache, "train_512.npy"), 9000)   # 43,445*512*512 ≈ 11.4 GB
chk("cache train_512.json", os.path.join(cache, "train_512.json"), 0.3)
chk("代码 cxr/train.py", os.path.join(root, "src_guosai", "cxr", "train.py"), 0.001)
try:
    import torch
    print(f"  [OK  ] torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  [OK  ] gpu {torch.cuda.get_device_name(0)}")
except Exception as e:
    print(f"  [FAIL] torch: {e}"); ok = False
print("  ==> 自检", "通过" if ok else "未通过")
sys.exit(0 if ok else 1)
EOF
if [ $? -ne 0 ]; then
  echo "  ✗ 自检未通过，退出（先修数据/缓存，别浪费 GPU 时间）"
  exit 1
fi

COMMON=(
  --cache-size 512
  --lr-backbone 0.0001 --lr-head 0.001
  --weight-decay 0.1 --warmup-epochs 2.0
  --label-smooth 0.03 --mixup 0.2 --cutmix 0.2
  --ema 0.0 --amp bf16
  --patient-smooth 0.3 --head-type lse --lse-alpha 0.25 --lse-tau 1.0
  --rot-deg 7.0 --scale-min 0.75
  --rbc-prob 0.25 --erase-prob 0.25
  --workers 2 --distill-weight 0.0
  --fold-csv merged/folds_merged.csv --valid-fold 5 --train-folds 0,1,2,3,4,5
  --arch efficientnet_b3 --batch-size 12 --drop-path 0.10
)

run_arm () {
  local n="$1"; local tag="$2"; shift 2
  local out="$ROOT/runs/$tag"
  echo ""
  echo "=== $n) $tag ==="
  if [ -f "$out/history.json" ]; then
    local got
    got=$($PY -c "import json,sys;print(len(json.load(open(sys.argv[1]))['history']))" "$out/history.json" 2>/dev/null || echo 0)
    if [ "$got" -ge 12 ]; then echo "  ⏭ 已完成 ($got 轮)，跳过"; return 0; fi
  fi
  local t0=$(date +%s)
  "$PY" -X utf8 -u -m cxr.train --out-dir "$out" "${COMMON[@]}" "$@" \
      > "$LOG/$tag.log" 2>&1
  local rc=$?
  local dt=$(( ($(date +%s) - t0) / 60 ))
  echo "  rc=$rc  ${dt} 分钟"
  if [ -f "$out/history.json" ]; then
    "$PY" -c "import json,sys;a=[r.get('val_auc') or 0 for r in json.load(open(sys.argv[1]))['history']];print('  %d 轮 末轮 %.4f（样本内）'%(len(a),a[-1]))" "$out/history.json" 2>/dev/null
    echo "  权重: $out/last.pt  $(du -h "$out/last.pt" 2>/dev/null | cut -f1)"
  fi
  return $rc
}

WHICH="${1:-all}"
case "$WHICH" in
  1|all) run_arm 1 b3_e16_s42   --img-size 384 --epochs 16 --seed 42 ;;
esac
case "$WHICH" in
  2|all) run_arm 2 b3_e16_s43   --img-size 384 --epochs 16 --seed 43 ;;
esac
case "$WHICH" in
  3|all) CXR_CLAHE=1 run_arm 3 b3_clahe     --img-size 384 --epochs 12 --seed 42 ;;
esac
case "$WHICH" in
  4|all) run_arm 4 b3_448       --img-size 448 --epochs 12 --seed 42 ;;
esac
# 臂 5/6：由 16 轮被证伪反推——12 轮可能已偏多，测更少轮次
case "$WHICH" in
  5|all) run_arm 5 b3_e8        --img-size 384 --epochs 8  --seed 42 ;;
esac
case "$WHICH" in
  6|all) run_arm 6 b3_e10       --img-size 384 --epochs 10 --seed 42 ;;
esac
# 臂 7/8/9：12 轮 B3 seed 银行（12 轮是已确认的泛化最优点，换 seed 只加多样性）
case "$WHICH" in
  7|all) run_arm 7 b3_e12_s46   --img-size 384 --epochs 12 --seed 46 ;;
esac
case "$WHICH" in
  8|all) run_arm 8 b3_e12_s47   --img-size 384 --epochs 12 --seed 47 ;;
esac
case "$WHICH" in
  9|all) run_arm 9 b3_e12_s48   --img-size 384 --epochs 12 --seed 48 ;;
esac

echo ""
echo "=== 全部结束 ==="
du -sh "$ROOT/runs"/* 2>/dev/null | tail -8
echo "把 last.pt 拉回本地后跑："
echo "  python tools/eval_single_slot.py runs/<tag>/last.pt <tag>"
