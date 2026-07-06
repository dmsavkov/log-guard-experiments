# Collect LLM report from finished runs (paths relative to results/).
# Usage:
#   .\scripts\collect_report.ps1 results/v0.2/baseline_filtered/20260628T210529Z
#   .\scripts\collect_report.ps1 results/v0.2/baseline_filtered/20260628T210529Z results/v0.2/llama_mapreduce_gemini/20260628T211709Z -Baseline results/v0.2/baseline_filtered/20260628T210529Z

param(
    [Parameter(Mandatory = $true, Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$Runs,
    [string]$Baseline,
    [string]$Out
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }

$args = @("analysis/collect_llm_report.py") + $Runs
if ($Baseline) { $args += @("--baseline", $Baseline) }
if ($Out) { $args += @("--out", $Out) }

& $py @args
