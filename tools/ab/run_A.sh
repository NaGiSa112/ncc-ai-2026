#!/usr/bin/env bash
# 队友 A 一键脚本（Linux / macOS / WSL）
# 任务：EfficientNet-B3@384 合并数据，seed 43 → seed 44
#      （B3 在最终集成里占 50% 权重，是主力成员）
#
# 用法：
#   ./run_A.sh /data/cxr_first /data/guosai_final
#   ./run_A.sh /data/cxr_first /data/guosai_final --batch-scale 0.5
#   ./run_A.sh /data/cxr_first /data/guosai_final --only b3_s43
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "用法: $0 <旧数据根> <新增数据根> [传给 oneclick.py 的其余参数]"
  echo "  例: $0 /data/cxr_first /data/guosai_final --batch-scale 0.5"
  exit 1
fi

OLD_ROOT="$1"; NEW_ROOT="$2"; shift 2
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

echo "repo = $REPO"
exec python "$REPO/tools/ab/oneclick.py" A \
  --repo "$REPO" --old-root "$OLD_ROOT" --new-root "$NEW_ROOT" "$@"
