"""알림 세션 판정 + 중복 발송 방지.

세션은 '실행 시각'이 아니라 '가장 최근에 마감한 장'으로 정한다.
GitHub 예약 실행은 몇 시간씩 늦게 도는 일이 잦아서, 시각으로 나누면
16:40 예약이 새벽에 돌 때 미국 세션으로 잘못 판정해 '이미 보냄'으로 건너뛰는 일이 생겼다.

- 한국 장(KR-날짜): 평일 15:40(KST) 이후 마감으로 봄
- 미국 장(US-미국날짜): 미국 평일 D 의 마감 = 한국 D+1 06:10 이후
- 수동 실행(FORCE_SESSION=KR|US) -> 그 시장의 가장 최근 마감
- 실행 계기: GitHub 예약은 늦거나 빠지는 일이 잦아(하루 통째로 누락된 날도 있음) 주 계기는 PC 작업 스케줄러
  (tools/radar-trigger.ps1 -> workflow_dispatch auto=yes). GitHub 예약은 백업. 어느 쪽이든 이미 보낸 세션은 건너뜀.
사용: python session.py check   -> GITHUB_OUTPUT 에 skip=true/false, session=KR|US 기록
"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SENT = ROOT / "track" / "sent_sessions.json"
KST = dt.timezone(dt.timedelta(hours=9))


def _weekday_back(d):
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def last_close(m, now):
    """시장 m 의 가장 최근 마감: (그 장의 날짜, 마감 시각 KST)."""
    if m == "KR":
        d = now.date() - dt.timedelta(days=0 if now.time() >= dt.time(15, 40) else 1)
        d = _weekday_back(d)
        return d, dt.datetime.combine(d, dt.time(15, 40), KST)
    d = _weekday_back((now - dt.timedelta(hours=6, minutes=10)).date() - dt.timedelta(days=1))
    return d, dt.datetime.combine(d + dt.timedelta(days=1), dt.time(6, 10), KST)


def current(now=None):
    now = now or dt.datetime.now(KST)
    f = os.environ.get("FORCE_SESSION")
    if f in ("KR", "US"):
        m = f
    else:   # 두 시장 중 더 최근에 마감한 쪽
        m = max(("KR", "US"), key=lambda x: last_close(x, now)[1])
    return m, f"{m}-{last_close(m, now)[0].isoformat()}"


def sent():
    return json.loads(SENT.read_text(encoding="utf-8")) if SENT.exists() else []


def mark(key):
    s = [k for k in sent() if k != key][-60:] + [key]
    SENT.parent.mkdir(exist_ok=True)
    SENT.write_text(json.dumps(s), encoding="utf-8")


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    m, key = current()
    # 사람이 누른 수동 실행만 강제 진행. PC 작업 스케줄러가 보낸 자동 요청(AUTO=yes)은 예약 실행처럼 중복 검사
    manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch" and os.environ.get("AUTO") != "yes"
    skip = (not manual) and key in sent()
    print(f"세션 {key} · {'이미 보냄 -> 건너뜀' if skip else '진행'}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"skip={'true' if skip else 'false'}\nsession={m}\n")
