#!/usr/bin/env bash
# 队友 B 一键脚本（Linux / macOS / WSL）
# 任务：RepViT-M0.9@448 seed43 → MobileViTv2-100@448 seed43 → ConvNeXt-Tiny@448 seed45
#      前两个是异构骨干（给集成加架构多样性），第三个是备用 Tiny seed
#
# 用法：
#   ./run_B.sh /data/cxr_first /data/guosai_final
#   ./run_B.sh /data/cxr_first /data/guosai_final --batch-scale 0.5
#   ./run_B.sh /data/cxr_first /data/guosai_final --only repvit_s43
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "用法: $0 <旧数据根> <新增数据根> [传给 oneclick.py 的其余参数]"
  echo "  例: $0 /data/cxr_first /data/guosai_final --batch-scale 0.5"
  exit 1
fi

OLD_ROOT="$1"; NEW_ROOT="$2"; shift 2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "repo = $REPO"
exec python "$REPO/tools/ab/oneclick.py" B \
  --repo "$REPO" --old-root "$OLD_ROOT" --new-root "$NEW_ROOT" "$@"
