"""월간 리뷰: 실전 추적 결과를 백테스트 기대치와 비교하고, 규칙 변경이 '허용'되는지 판정.

과최적화 방지 원칙
1. 매달 하는 건 '측정'뿐. 규칙 변경은 아래 조건을 모두 만족할 때만 검토한다.
   - 해당 시장 현재 버전 종료 거래 >= REVIEW_MIN_TRADES
   - 마지막 변경 후 >= MIN_DAYS_BETWEEN_CHANGES
   - 경고 신호: 승률이 기대치보다 통계적으로 낮음(단측 5%) 또는 PF < 1
2. 바꾸려는 규칙은 실전 기록만이 아니라 장기 백테스트(학습 ~2009 / 검증 2010~) 둘 다에서 나아져야 채택.
3. 버그·데이터 오류 수정은 규칙 변경이 아니므로 즉시 반영.
4. 기록은 지우지 않고 rule_version 별로 따로 집계.
"""
import datetime as dt
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

ROOT = Path(__file__).parent
LOG = ROOT / "track" / "signals.csv"
STATE = ROOT / "track" / "review_state.json"
OUT = ROOT / "results" / "review.json"


def stats(x):
    r = x["R"].astype(float).dropna()
    if len(r) == 0:
        return {"n": 0}
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": int(len(r)), "win": round(float((r > 0).mean()), 3), "avgR": round(float(r.mean()), 3),
            "medR": round(float(r.median()), 3), "PF": round(float(pos / neg), 2) if neg > 0 else None,
            "days": round(float(x["days"].astype(float).mean()), 1)}


def warn(market, s):
    """v5: 판단 기준은 승률이 아니라 기대값(거래당 평균 R). 평균 R 이 기대치보다 통계적으로 낮으면 경고."""
    e = C.EXPECT[market]
    out = []
    n = s.get("n", 0)
    if n >= 30:
        z = (s["avgR"] - e["avgR"]) / (e["stdR"] / math.sqrt(n))
        if z < -1.645:
            out.append(f"평균 {s['avgR']:+.2f}R < 기대 {e['avgR']:+.2f}R (z={z:.1f})")
        if s.get("PF") is not None and s["PF"] < 1:
            out.append(f"PF {s['PF']} < 1 (손실 합이 이익 합보다 큼)")
    return out


def build():
    log = pd.read_csv(LOG, dtype={"symbol": str}) if LOG.exists() else pd.DataFrame()
    st = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
    last_change = st.get("last_change", "2026-11-28")
    res = {"date": dt.date.today().isoformat(), "rule_version": C.RULE_VERSION, "last_change": last_change,
           "markets": {}}
    if log.empty:
        return res, st
    cur = log[log["rule_version"] == C.RULE_VERSION]
    days_since = (dt.date.today() - dt.date.fromisoformat(last_change)).days
    for m in ["US", "KR"]:
        x = cur[cur["market"] == m]
        taken, shadow = x[x["taken"] == 1], x[x["taken"] == 0]
        closed = taken[taken["status"] == "종료"]
        s = stats(closed)
        w = warn(m, s)
        ready = s.get("n", 0) >= C.REVIEW_MIN_TRADES and days_since >= C.MIN_DAYS_BETWEEN_CHANGES
        res["markets"][m] = {
            "closed": s, "open": int((taken["status"] == "보유").sum()),
            "open_R": round(float(taken[taken["status"] == "보유"]["R"].astype(float).mean()), 2)
            if (taken["status"] == "보유").any() else None,
            "pending": int((taken["status"] == "대기").sum()),
            "not_triggered": int((taken["status"] == "미발동").sum()),
            "shadow_closed": stats(shadow[shadow["status"] == "종료"]),
            "by_ev": {k: stats(x[(x["status"] == "종료") & g]) for k, g in
                      [("기대값 높음(매수)", x["taken"] == 1), ("기대값 낮음(제외)", x["action"] == "기대값 낮음")]},
            "by_value": {k: stats(closed[closed["fv_label"] == k]) for k in ["저평가", "적정", "고평가"]},
            "expect": C.EXPECT[m], "warnings": w,
            "verdict": ("규칙 점검 필요" if ready and w else
                        "정상 범위" if ready else
                        f"표본 쌓는 중 ({s.get('n', 0)}/{C.REVIEW_MIN_TRADES}건) - 규칙 변경 보류"),
        }
    return res, st


def message(res, month):
    lines = [f"🗓 <b>월간 실전 리뷰</b> · {month}", f"규칙 {res['rule_version']}", ""]
    for m, lab in (("KR", "🇰🇷 한국"), ("US", "🇺🇸 미국")):
        g = res["markets"].get(m)
        if not g:
            continue
        s, e = g["closed"], g["expect"]
        lines.append(f"<b>{lab}</b>")
        if s.get("n"):
            lines.append(f"  종료 {s['n']}건 · 기대값(평균) {s['avgR']:+.2f}R (백테스트 {e['avgR']:+.2f}) · PF {s['PF'] or '-'}")
            lines.append(f"  <i>승률 {s['win']:.0%} (참고: 이 전략은 열 번 중 6~7번 작게 잃고 가끔 크게 법니다)</i>")
        else:
            lines.append("  종료 거래 없음")
        lines.append(f"  보유 {g['open']} · 대기 {g['pending']} · 미발동 {g['not_triggered']}")
        sh = g["shadow_closed"]
        if sh.get("n"):
            lines.append(f"  지수필터로 막은 거래 {sh['n']}건 평균 {sh['avgR']:+.2f}R")
        for w in g["warnings"]:
            lines.append(f"  ⚠️ {w}")
        lines.append(f"  → <b>{g['verdict']}</b>")
        lines.append("")
    lines.append("<i>표본이 적을 때 결과는 운의 영향이 큽니다. 규칙은 50건 이상·3개월 간격·장기 백테스트 통과 시에만 바꿉니다.</i>")
    return "\n".join(lines)


def main():
    res, st = build()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, default=str), encoding="utf-8")
    month = dt.date.today().strftime("%Y-%m")
    force = "--send" in sys.argv
    if st.get("last_report") == month and not force:
        print("이번 달 리뷰 이미 발송")
        return
    text = message(res, (dt.date.today().replace(day=1) - dt.timedelta(days=1)).strftime("%Y-%m"))
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if "--dry" in sys.argv or not tok or not chat:
        print(text)
        return
    import requests
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", timeout=20,
                      json={"chat_id": chat, "text": text, "parse_mode": "HTML"})
    print("월간 리뷰 텔레그램:", r.status_code)
    if r.ok:
        st["last_report"] = month
        STATE.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
