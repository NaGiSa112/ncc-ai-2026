#!/usr/bin/env bash
# 定时器：等到本地时间 19:30 再启动 DINOv2 60 轮（用户要求的排期）。
#
# 逻辑
# ----
# 1. 轮询到 19:30
# 2. 若那时还有训练在跑，再等最多 10 分钟；到 19:40 无论如何开始（DINO 要跑满 60 轮）
# 3. 调 cloud_dino.sh
#
# 为什么不用 `at`
# ------
# 精简镜像里常常没有 atd，且 at 的时区/环境不可控。轮询 date 最稳。
set -uo pipefail

START_HHMM="${START_HHMM:-1830}"
HARD_HHMM="${HARD_HHMM:-1845}"
LOG=/root/grid/log/dino_timer.out

echo "[$(date '+%F %T')] 定时器启动，目标 $START_HHMM，硬上限 $HARD_HHMM" | tee -a "$LOG"

while [ "$(date +%H%M)" -lt "$START_HHMM" ]; do
  sleep 30
done
echo "[$(date '+%F %T')] 到达 $START_HHMM" | tee -a "$LOG"

# 等 GPU 空出来（最多到 HARD_HHMM）
while pgrep -f "cxr.train" > /dev/null 2>&1; do
  if [ "$(date +%H%M)" -ge "$HARD_HHMM" ]; then
    echo "[$(date '+%F %T')] 到硬上限仍有任务在跑，强行开始 DINOv2" | tee -a "$LOG"
    pkill -f "cloud_b3_arms" 2>/dev/null || true
    pkill -f "cxr.train" 2>/dev/null || true
    sleep 5
    break
  fi
  sleep 60
done

echo "[$(date '+%F %T')] 启动 DINOv2" | tee -a "$LOG"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee -a "$LOG"
PY=/root/miniconda3/bin/python3 bash /root/grid/cloud_dino.sh >> "$LOG" 2>&1
echo "[$(date '+%F %T')] DINOv2 结束 rc=$?" | tee -a "$LOG"
