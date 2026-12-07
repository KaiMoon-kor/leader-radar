# 주도주 레이더 실행 요청 (Windows 작업 스케줄러가 호출).
# GitHub 예약 실행은 늦거나 빠지는 일이 잦아 PC 에서 정해진 시각에 workflow_dispatch(auto=yes)를 보낸다.
# 이미 보낸 세션이면 워크플로의 check 단계가 10초 안에 건너뛰므로 여러 번 불러도 알림은 한 번만 간다.
# 등록: tools\radar-trigger-install.ps1
$ErrorActionPreference = "Stop"
$env:GH_CONFIG_DIR = "C:\Users\zxcvb\tools\gh-config"
$gh = "C:\Users\zxcvb\tools\gh\bin\gh.exe"
$log = Join-Path $env:LOCALAPPDATA "radar-trigger.log"
$stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
for ($i = 1; $i -le 5; $i++) {          # 인터넷이 막 연결된 직후(절전 해제 등)를 대비해 재시도
    try {
        $out = & $gh workflow run daily.yml -R KaiMoon-kor/leader-radar -f auto=yes 2>&1
        if ($LASTEXITCODE -eq 0) {
            Add-Content $log "$stamp OK  $out" -Encoding utf8
            exit 0
        }
        Add-Content $log "$stamp try$i FAIL $out" -Encoding utf8
    } catch {
        Add-Content $log "$stamp try$i ERR $_" -Encoding utf8
    }
    Start-Sleep -Seconds 60
}
exit 1
