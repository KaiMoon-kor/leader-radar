# radar-trigger.ps1 을 Windows 작업 스케줄러에 등록 (현재 사용자, 관리자 권한 불필요).
# 한국 장 마감 후: 평일 16:45 / 17:45 / 19:00   미국 장 마감 후: 화~토 06:40 / 07:40 / 09:00 (한국 시각)
# 같은 세션의 두 번째 요청부터는 워크플로가 건너뛴다. 놓친 시각은 PC 가 켜지는 즉시 실행(StartWhenAvailable).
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
