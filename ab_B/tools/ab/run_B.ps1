<#
  队友 B 一键脚本（Windows / PowerShell）
  任务：RepViT-M0.9@448 seed43 → MobileViTv2-100@448 seed43 → ConvNeXt-Tiny@448 seed45
        前两个是异构骨干（给集成加架构多样性），第三个是备用 Tiny seed

  用法：
    .\run_B.ps1 -OldRoot D:\data\cxr_first -NewRoot D:\data\guosai_final

  可选：
    -Work      工作目录（默认 <repo>\..\ab_work）
    -BatchScale 显存紧张时设 0.5
    -SkipCache  缓存已建过
    -Only      只跑某个 tag，如 repvit_s43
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

$args_ = @($script, "B", "--repo", $repo, "--old-root", $OldRoot, "--new-root", $NewRoot,
           "--batch-scale", $BatchScale)
if ($Work)      { $args_ += @("--work", $Work) }
if ($SkipCache) { $args_ += "--skip-cache" }
if ($Only)      { $args_ += @("--only", $Only) }

Write-Host "python $($args_ -join ' ')" -ForegroundColor DarkGray
& $py @args_
exit $LASTEXITCODE
