# Leader radar: ask GitHub to run daily.yml (called by Windows Task Scheduler).
# GitHub cron is often hours late or skipped entirely, so this PC dispatches the workflow on time (auto=yes).
# If the session was already sent, the workflow's check job skips in ~10s, so calling this repeatedly is safe.
# Keep this file ASCII-only: Windows PowerShell 5.1 misreads UTF-8 without BOM.
# Install: tools\radar-trigger-install.ps1
$env:GH_CONFIG_DIR = "C:\Users\zxcvb\tools\gh-config"
$gh = "C:\Users\zxcvb\tools\gh\bin\gh.exe"
$log = Join-Path $env:LOCALAPPDATA "radar-trigger.log"
for ($i = 1; $i -le 5; $i++) {          # retry: network may not be up right after wake from sleep
    $stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
    try {
        $out = (& $gh workflow run daily.yml -R KaiMoon-kor/leader-radar -f auto=yes 2>&1) -join " "
        if ($LASTEXITCODE -eq 0) {
            Add-Content -Path $log -Value "$stamp OK $out"
            exit 0
        }
        Add-Content -Path $log -Value "$stamp try$i FAIL $out"
    } catch {
        Add-Content -Path $log -Value "$stamp try$i ERR $_"
    }
    Start-Sleep -Seconds 60
}
exit 1
