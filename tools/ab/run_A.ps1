<#
  队友 A 一键脚本（Windows / PowerShell）
  任务：EfficientNet-B3@384 合并数据，seed 43 → seed 44
        （B3 在最终集成里占 50% 权重，是主力成员）

  用法：
    .\run_A.ps1 -OldRoot D:\data\cxr_first -NewRoot D:\data\guosai_final

  可选：
    -Work      工作目录（默认 <repo>\..\ab_work）
    -BatchScale 显存紧张时设 0.5
    -SkipCache  缓存已建过
    -Only      只跑某个 tag，如 b3_s43
#>
param(
    [Parameter(Mandatory = $true)][string]$OldRoot,
    [Parameter(Mandatory = $true)][string]$NewRoot,
    [string]$Work = "",
    [double]$BatchScale = 1.0,
    [switch]$SkipCache,
    [string]$Only = ""
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$script = Join-Path $PSScriptRoot "oneclick.py"

$py = "python"
if (Get-Command py -ErrorAction SilentlyContinue) { $py = "py" }

$args_ = @($script, "A", "--repo", $repo, "--old-root", $OldRoot, "--new-root", $NewRoot,
           "--batch-scale", $BatchScale)
if ($Work)      { $args_ += @("--work", $Work) }
if ($SkipCache) { $args_ += "--skip-cache" }
if ($Only)      { $args_ += @("--only", $Only) }

Write-Host "python $($args_ -join ' ')" -ForegroundColor DarkGray
& $py @args_
exit $LASTEXITCODE
