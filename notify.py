"""텔레그램 알림 (Bot API 직접 호출). 폰에서 한눈에 보이도록 짧은 줄 + 굵은 글씨 + 대시보드 버튼.

환경변수 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 가 있으면 보낸다. 없거나 --dry 면 화면에만 출력.
"""
import html
import json
import os
import sys
from pathlib import Path

import requests

SITE = "https://kaimoon-kor.github.io/leader-radar/"
ROOT = Path(__file__).parent
BUY = ["매수 검토", "매수 검토(거래량 확인)", "돌파 대기"]
WAIT = ["지수 약세 보류", "관찰"]
MAX_ROWS = 5


def e(s):
    return html.escape(str(s or ""))


def price(v, kr):
    return f"{v:,.0f}원" if kr else f"${v:,.2f}"


def short(name, n=12):
    name = str(name or "")
    for cut in (", Inc.", " Inc.", " Inc", " Corporation", " Corp.", " Corp", " Holdings", " Ltd.", " plc", " Co."):
        name = name.replace(cut, "")
    name = name.strip(" ,")
    return name if len(name) <= n else name[: n - 1] + "…"


def cand(r):
    kr = r["market"] == "KR"
    head = f"<b>{e(short(r['name']) if kr else r['symbol'])}</b>"
    if not kr:
        head += f" {e(short(r['name']))}"
    rr = r.get("rr_now") if str(r.get("state", "")).startswith("돌파") else r.get("rr")
    bits = [f"진입 {price(r['plan_entry'], kr)}"]
    if r.get("stop_pct") is not None:
        bits.append(f"손절 -{r['stop_pct'] * 100:.0f}%")
    if rr:
        bits.append(f"손익비 {rr:.1f}")
    tag = [r["action"]]
    if r.get("conf") is not None:
        tag.append(f"신뢰 {r['conf']:.0f}")
    if r.get("fv_label"):
        tag.append(r["fv_label"])
    if any(x.get("tone") == "악재" for x in (r.get("dart") or [])):
        tag.append("⚠️공시")
    return f"{head}\n  {' · '.join(bits)}\n  <i>{e(' · '.join(tag))}</i>"


def holding_block(hs):
    if not hs:
        return []
    out = ["", "<b>💼 보유 종목</b>"]
    ok = []
    for h in sorted(hs, key=lambda x: (-x.get("level", 0), x.get("pnl", 0))):
        if "close" not in h:
            out.append(f"⚪ {e(short(h['name'], 16))} · {e(h['status'])}")
            continue
        pnl = f"{h['pnl']:+.1%}"
        if h.get("level", 0) == 0:
            ok.append(f"{e(short(h['name'], 10))} {pnl}")
            continue
        mark = "🔴" if h["level"] == 2 else "🟡"
        out.append(f"{mark} <b>{e(short(h['name'], 16))}</b> {pnl}\n  {e(h['status'])}")
        for x in (h.get("dart") or []):
            out.append(f"  📄 {e(x['tone'])} {e(x['date'][5:])} {e(x['title'])}")
    if ok:
        out.append("🟢 " + " · ".join(ok))
    return out


def build():
    d = json.loads((ROOT / "site" / "data" / "latest.json").read_text(encoding="utf-8"))
    hp = ROOT / "results" / "holdings.json"
    hs = json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else []

    reg = d["regime"]
    idx = []
    for m, k, lab in (("KR", "KOSPI", "코스피"), ("US", "SPY", "S&P")):
        v = reg.get(m, {}).get("index", {}).get(k)
        if v:
            idx.append(f"{lab} {'▲' if v['above200'] else '▼'}")
    down = sum("▼" in x for x in idx)
    mood = "조정장" if down == len(idx) else "상승장" if down == 0 else "혼조"

    lines = [f"📡 <b>주도주 레이더</b> · {d['date'][5:].replace('-', '/')}",
             f"{' · '.join(idx)} (200일선) · <b>{mood}</b>"]
    # 200일선 돌파/이탈 알림 (조건부 레버리지 사용 시 지수 ETF 조정 시점)
    sp = ROOT / "track" / "regime_state.json"
    prev = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
    now = {}
    for m, k, lab in (("KR", "KOSPI", "코스피"), ("US", "SPY", "S&P500")):
        v = reg.get(m, {}).get("index", {}).get(k)
        if not v:
            continue
        now[k] = bool(v["above200"])
        if k in prev and prev[k] != now[k]:
            lines.append(f"🔔 <b>{lab} 200일선 {'위로 돌파' if now[k] else '아래로 이탈'}</b> → 조건부 레버리지 "
                         f"{'재개 가능' if now[k] else '1배로 축소'}")
    sp.parent.mkdir(exist_ok=True)
    sp.write_text(json.dumps(now), encoding="utf-8")
    lines += holding_block(hs)

    c = d["candidates"]
    buy = [r for r in c if r["action"] in BUY]
    wait = [r for r in c if r["action"] in WAIT]
    key = lambda r: (BUY.index(r["action"]) if r["action"] in BUY else 9, -(r.get("conf") or 0))
    lines += ["", "<b>🎯 매수 후보</b>"]
    if buy:
        for r in sorted(buy, key=key)[:MAX_ROWS]:
            lines += [cand(r)]
    else:
        lines.append("오늘 매수 신호 없음")
    if wait:
        lines += ["", f"<b>👀 대기 {len(wait)}</b> (지수 회복·돌파 시 후보)"]
        for r in sorted(wait, key=lambda r: -(r.get("conf") or 0))[:MAX_ROWS - min(len(buy), MAX_ROWS - 2)]:
            lines += [cand(r)]
    return "\n".join(lines)


def main():
    text = build()
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if "--dry" in sys.argv or not tok or not chat:
        print(text)
        return
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", timeout=20, json={
        "chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True,
        "reply_markup": {"inline_keyboard": [[{"text": "📊 대시보드 열기", "url": SITE}]]}})
    print("텔레그램:", r.status_code, r.json().get("description", "ok"))
    r.raise_for_status()


if __name__ == "__main__":
    main()
