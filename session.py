"""알림 세션 판정 + 중복 발송 방지.

KST 13:00~22:59 실행 -> 'KR' (국장 마감, 그날 날짜)
KST 05:00~12:59 실행 -> 'US' (미장 마감, 전날 미국 날짜)
그 밖 / 수동 실행(FORCE_SESSION) -> 환경변수 또는 시간에 가까운 쪽.
GitHub 예약 실행은 늦거나 빠질 수 있어 백업 시각에도 돌리고, 이미 보낸 세션이면 건너뛴다.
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


def current():
    f = os.environ.get("FORCE_SESSION")
    now = dt.datetime.now(KST)
    if f in ("KR", "US"):
        m = f
    else:
        m = "KR" if 13 <= now.hour < 23 else "US"
    day = now.date() if m == "KR" else (now - dt.timedelta(days=1 if now.hour < 13 else 0)).date()
    return m, f"{m}-{day.isoformat()}"


def sent():
    return json.loads(SENT.read_text(encoding="utf-8")) if SENT.exists() else []


def mark(key):
    s = [k for k in sent() if k != key][-60:] + [key]
    SENT.parent.mkdir(exist_ok=True)
    SENT.write_text(json.dumps(s), encoding="utf-8")


if __name__ == "__main__" and sys.argv[1:] == ["check"]:
    m, key = current()
    manual = os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
    skip = (not manual) and key in sent()
    print(f"세션 {key} · {'이미 보냄 -> 건너뜀' if skip else '진행'}")
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as fh:
            fh.write(f"skip={'true' if skip else 'false'}\nsession={m}\n")
