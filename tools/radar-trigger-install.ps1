# Register radar-trigger.ps1 in Windows Task Scheduler (current user, no admin needed).
# After KR close: Mon-Fri 16:45 / 17:45 / 19:00 KST.  After US close: Tue-Sat 06:40 / 07:40 / 09:00 KST.
# Later calls for the same session are skipped by the workflow. Missed times run as soon as the PC is on.
# Keep this file ASCII-only (Windows PowerShell 5.1).
$script = Join-Path $PSScriptRoot "radar-trigger.ps1"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$script`""
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Minutes 15) -MultipleInstances IgnoreNew
$kr = "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"
$us = "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"
$triggers = @()
foreach ($t in "16:45", "17:45", "19:00") { $triggers += New-ScheduledTaskTrigger -Weekly -DaysOfWeek $kr -At $t }
foreach ($t in "06:40", "07:40", "09:00") { $triggers += New-ScheduledTaskTrigger -Weekly -DaysOfWeek $us -At $t }
Register-ScheduledTask -TaskName "LeaderRadarTrigger" -Action $action -Trigger $triggers -Settings $settings `
    -Description "Leader radar: dispatch GitHub workflow daily.yml (C:\Users\zxcvb\trade\tools\radar-trigger.ps1)" -Force | Out-Null
Get-ScheduledTask -TaskName "LeaderRadarTrigger" | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
