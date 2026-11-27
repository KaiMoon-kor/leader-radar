# 주도주 레이더 일일 실행: 스크리닝 -> 내러티브/비중 -> 대시보드용 파일
# 사용: powershell -ExecutionPolicy Bypass -File C:\Users\zxcvb\trade\run_daily.ps1 [kr|us|all]
param([string]$Market = "all")
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$log = Join-Path $PSScriptRoot ("results\log_{0:yyyyMMdd_HHmm}.txt" -f (Get-Date))
& $py screen.py $Market *>> $log
& $py report.py *>> $log
& $py export.py *>> $log
Write-Output "완료: results\latest.json, results\dash\*.json (로그: $log)"
