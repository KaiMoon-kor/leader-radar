"""텔레그램 알림 (Bot API 직접 호출, Claude 플러그인 불필요).

환경변수 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 가 있으면 오늘 요약을 보낸다. 없으면 조용히 건너뜀.
GitHub Actions에서는 저장소 Settings → Secrets and variables → Actions 에 두 값을 등록.
"""
import json
import os
from pathlib import Path

import requests

SITE = "https://kaimoon-kor.github.io/leader-radar/"
SRC = Path(__file__).parent / "site" / "data" / "latest.json"
SHOW = ["매수 검토", "매수 검토(거래량 확인)", "돌파 대기", "지수 약세 보류", "관찰"]


def fmt(r):
    kr = r["market"] == "KR"
    p = lambda v: f"{v:,.0f}" if kr else f"${v:,.2f}"
    rr = r.get("rr_now") if str(r.get("state", "")).startswith("돌파") else r.get("rr")
    s = f"• {r['name']} ({r['symbol']}) — {r['action']}\n  진입 {p(r['plan_entry'])} / 손절 {p(r['stop'])}"
    if rr:
        s += f" / 손익비 {rr:.1f}"
    if r.get("conf") is not None:
        s += f" / 신뢰도 {r['conf']:.0f}"
    if r.get("fv_label"):
        s += f" / {r['fv_label']}"
    return s


def main():
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("텔레그램 설정 없음 - 건너뜀")
        return
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rows = [r for r in d["candidates"] if r["action"] in SHOW]
    rows.sort(key=lambda r: (SHOW.index(r["action"]), -(r.get("conf") or 0)))
    reg = d["regime"]
    idx = " · ".join(f"{k} {'200선 위' if v['above200'] else '200선 아래'}"
                     for m in ("KR", "US") if m in reg for k, v in reg[m]["index"].items() if k in ("KOSPI", "SPY"))
    lines = [f"📡 주도주 레이더 {d['date']}", idx, ""]
    lines += [fmt(r) for r in rows[:12]] or ["오늘은 조건을 통과한 종목이 없습니다."]
    hp = Path(__file__).parent / "results" / "holdings.json"
    hs = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else []
    if hs:
        lines += ["", "💼 보유 종목"]
        for h in sorted(hs, key=lambda x: -x.get("level", 0)):
            mark = "🔴" if h.get("level") == 2 else "🟡" if h.get("level") == 1 else "🟢"
            if "close" in h:
                kr = h["market"] == "KR"
                p = (lambda v: f"{v:,.0f}") if kr else (lambda v: f"${v:,.2f}")
                lines.append(f"{mark} {h['name']} {p(h['close'])} ({h['pnl']:+.1%}) · 50일선 {p(h['sma50'])} · {h['status']}")
            else:
                lines.append(f"{mark} {h['name']} · {h['status']}")
            for x in (h.get("dart") or []):
                lines.append(f"   공시 {x['tone']}: {x['date']} {x['title']}")
    lines += ["", SITE]
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                      json={"chat_id": chat, "text": "\n".join(lines), "disable_web_page_preview": True}, timeout=20)
    print("텔레그램:", r.status_code, r.json().get("description", "ok"))
    r.raise_for_status()


if __name__ == "__main__":
    main()
