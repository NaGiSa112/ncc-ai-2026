# 算力监控（自动刷新，供其他对话读取）
# 用法：  powershell -File E:\挑战赛\tools\monitor_all.ps1            # 单次
#         powershell -File E:\挑战赛\tools\monitor_all.ps1 -Loop 300  # 每 300 秒刷新
#
# 输出：
#   reports\算力监控_实时.md   ← 人类可读快照（其他对话读这个）
#   reports\算力监控_历史.csv  ← 每次追加一行，便于看趋势

param(
    [int]$Loop = 0,
    [int]$Rounds = 0
)

$ErrorActionPreference = 'Continue'
$ROOT = 'E:\挑战赛'
$OUT_MD = Join-Path $ROOT 'reports\算力监控_实时.md'
$OUT_CSV = Join-Path $ROOT 'reports\算力监控_历史.csv'
$PLINK = Join-Path $ROOT '.tools\putty\plink.exe'
$FP = 'SHA256:EPstg8jNN+u3Bs1JyQOqlBeq3w+a4VynoJAe48YnIV0'

$HOSTS = @(
    @{ N = 'E24'; H = 'connect.westd.seetacloud.com'; P = 25062
       W = 'Jc5sQeucG_8zYCaWtN_uPY/J2ep6xFuM'; Plan = 'arms 1(b3_e16_s42) -> 2(b3_e16_s43)' }
    @{ N = 'E17'; H = 'connect.weste.seetacloud.com'; P = 49083
       W = '-sqdpgRJDqtDyad1wNbJRyj_FvXk@Mfp'; Plan = 'arms 3(b3_clahe) -> 4(b3_448)' }
)

$PROBE = @'
for f in $(ls -t /root/grid/log/b3_*.log 2>/dev/null); do [ -e "$f" ] || continue
  n=$(basename "$f" .log)
  last=$(grep -E '^\s+e[0-9]+ ' "$f" | tail -1)
  echo "ARM|$n|$last"
done
for d in /root/grid/runs/b3_*; do [ -f "$d/history.json" ] || continue
  ep=$(/root/miniconda3/bin/python3 -c "import json,sys;print(len(json.load(open(sys.argv[1]))['history']))" "$d/history.json" 2>/dev/null)
  echo "EPOCHS|$(basename $d)|$ep"
done
echo "GPU|$(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | tr -d '\n')"
echo "PROCS|$(pgrep -c -f cxr.train 2>/dev/null || echo 0)"
df -h / | tail -1 | awk '{print "DISK|"$4" free"}'
'@

function Get-CloudRows {
    param($h)
    $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($PROBE))
    $cmd = "echo $b64 | base64 -d > /tmp/.m.sh && bash /tmp/.m.sh; rm -f /tmp/.m.sh"
    $out = & $PLINK -batch -P $h.P -hostkey $FP -pw $h.W "root@$($h.H)" $cmd 2>&1
    if ($LASTEXITCODE -ne 0) {
        return @{ Err = (($out | Select-Object -First 1) -as [string]); Rows = @() }
    }
    return @{ Err = $null; Rows = @($out | ForEach-Object { $_.ToString().Trim() } | Where-Object { $_ }) }
}

function Snapshot {
    $now = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    $md = [System.Text.StringBuilder]::new()
    [void]$md.AppendLine("# 算力监控快照")
    [void]$md.AppendLine()
    [void]$md.AppendLine("> 自动生成于 **$now** ｜ 由 ``tools/monitor_all.ps1`` 每 5 分钟刷新")
    [void]$md.AppendLine("> 其他对话直接读本文件即可，不需要 SSH。")
    [void]$md.AppendLine()
    [void]$md.AppendLine("> ## ⚠️ 读训练日志的纪律（必须遵守）")
    [void]$md.AppendLine("> ")
    [void]$md.AppendLine("> 云端/本地训练日志里的 ``val_auc``、``per_class``、``best`` **全部算在 fold 5 上**，")
    [void]$md.AppendLine("> 而合并数据版**训练时就包含 fold 5** ⇒ **这些是样本内读数，不是泛化性能。**")
    [void]$md.AppendLine("> ")
    [void]$md.AppendLine("> **实测反例（12-04）**：B3 16 轮样本内 val_auc 0.9386（优于 12 轮的 0.9193），")
    [void]$md.AppendLine("> 弱类样本内 c1 +0.050 / c4 +0.050 / c8 +0.049；")
    [void]$md.AppendLine("> 但官方 valid 单槽对照是 **Δ −0.0070，P(Δ>0)=1.5%**，c1 的 AP 反而 **−0.0437**。")
    [void]$md.AppendLine("> ")
    [void]$md.AppendLine("> **唯一可用的判据**：官方 valid 单槽对照的 Δ 与 P(Δ>0)，或平台回分。")
    [void]$md.AppendLine("> **不得**把逐类数值的刷新称为「刷新历史成绩」或「改善弱类」。")
    [void]$md.AppendLine()

    # ---------- 本地 ----------
    [void]$md.AppendLine("## 一、本地 4090D（14 段队列）")
    [void]$md.AppendLine()
    $gpu = (& nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader 2>&1) -join ' '
    $b3hist = Join-Path $ROOT 'runs\b3_merged_e20\history.json'
    $b3ep = 0
    if (Test-Path $b3hist) { try { $b3ep = (Get-Content $b3hist -Raw | ConvertFrom-Json).history.Count } catch { } }
    $b3line = (Get-Content (Join-Path $ROOT 'runs\b3_e20.log') -Encoding UTF8 -ErrorAction SilentlyContinue |
        Select-String -Pattern '^\s+e\d+ \d+/' | Select-Object -Last 1).Line
    [void]$md.AppendLine("| 项 | 值 |")
    [void]$md.AppendLine("|---|---|")
    [void]$md.AppendLine("| GPU | $($gpu.Trim()) |")
    [void]$md.AppendLine("| 当前任务 | B3@384 **20 轮**（合并 43k，R1 的欠训假设） |")
    [void]$md.AppendLine("| 完成轮次 | **$b3ep / 20** |")
    [void]$md.AppendLine("| 最新进度 | ``$("$b3line".Trim())`` |")
    [void]$md.AppendLine()
    [void]$md.AppendLine("**排队中（13 段）**：clahe_tiny448_s42 → tiny448_s42_r384 → tiny448_s42_e20 → 10 个折诚实筛选臂")
    [void]$md.AppendLine()

    # ---------- 云端 ----------
    [void]$md.AppendLine("## 二、云端 4080 SUPER ×2")
    [void]$md.AppendLine()
    [void]$md.AppendLine("| 机器 | 计划 | GPU | 当前臂 | 进度 | 完成轮次 |")
    [void]$md.AppendLine("|---|---|---|---|---|---|")
    $summary = @()
    foreach ($h in $HOSTS) {
        $r = Get-CloudRows $h
        if ($r.Err) {
            [void]$md.AppendLine("| $($h.N) | $($h.Plan) | ❌ 连不上 | — | $($r.Err.Substring(0, [Math]::Min(40, $r.Err.Length))) | — |")
            $summary += "$($h.N):ERR"
            continue
        }
        $gpuC = ($r.Rows | Where-Object { $_ -like 'GPU|*' }) -replace '^GPU\|', ''
        $procs = ($r.Rows | Where-Object { $_ -like 'PROCS|*' }) -replace '^PROCS\|', ''
        $arms = $r.Rows | Where-Object { $_ -like 'ARM|*' }
        $eps = $r.Rows | Where-Object { $_ -like 'EPOCHS|*' }
        $cur = if ($arms) { ($arms | Select-Object -First 1).Split('|')[1] } else { '（无）' }
        $prog = if ($arms) { ($arms | Select-Object -First 1).Split('|')[2].Trim() } else { '' }
        $done = if ($eps) {
            ($eps | ForEach-Object { $p = $_.Split('|'); "$($p[1])=$($p[2])" }) -join ' '
        } else { '—' }
        [void]$md.AppendLine("| $($h.N) | $($h.Plan) | $($gpuC.Trim()) | ``$cur`` | $prog | $done |")
        $summary += "$($h.N):$cur"
    }
    [void]$md.AppendLine()

    # ---------- 时间表 ----------
    [void]$md.AppendLine("## 三、预计时间表")
    [void]$md.AppendLine()
    [void]$md.AppendLine("| 线 | 剩余 | 预计完成 |")
    [void]$md.AppendLine("|---|---|---|")
    $remLocal = [Math]::Max(0, 20 - $b3ep) * 10.3
    [void]$md.AppendLine("| 本地 B3-20ep | $([Math]::Round($remLocal,0)) 分钟 | $((Get-Date).AddMinutes($remLocal).ToString('HH:mm')) |")
    [void]$md.AppendLine("| E24 两臂 | 各约 92+ 分钟 | 约 15:30 |")
    [void]$md.AppendLine("| E17 两臂 | 约 70+95 分钟 | 约 15:20 |")
    [void]$md.AppendLine("| 本地其余 13 段 | 约 9 小时 | 明日 02:00 前后 |")
    [void]$md.AppendLine()
    [void]$md.AppendLine("## 四、纪律提醒")
    [void]$md.AppendLine()
    [void]$md.AppendLine("- 云端权重**拉回本地**后用 ``tools/eval_single_slot.py`` 评估（统一入口，避免环境差异）")
    [void]$md.AppendLine("- 任何新候选必须**单变量**，便于归因")
    [void]$md.AppendLine("- 改了成员数的包**必须**上 T4 量三轮 cost（上限 100 ms/study）")
    [void]$md.AppendLine("- 云端跑完立刻关机，不留空转")

    Set-Content -Path $OUT_MD -Value $md.ToString() -Encoding UTF8

    if (-not (Test-Path $OUT_CSV)) {
        Set-Content -Path $OUT_CSV -Value 'time,local_b3_epochs,cloud_summary' -Encoding UTF8
    }
    Add-Content -Path $OUT_CSV -Value "$now,$b3ep,$($summary -join ';')" -Encoding UTF8
    Write-Host "  [$now] 已写 $OUT_MD  （本地 $b3ep/20；$($summary -join ' ')）"
}

$i = 0
do {
    $i++
    try { Snapshot } catch { Write-Host "  快照失败: $_" }
    if ($Loop -gt 0 -and ($Rounds -eq 0 -or $i -lt $Rounds)) { Start-Sleep -Seconds $Loop }
} while ($Loop -gt 0 -and ($Rounds -eq 0 -or $i -lt $Rounds))
