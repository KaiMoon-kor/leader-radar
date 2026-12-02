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
    rr = r.get("rr")
    bits = [f"진입 {price(r['plan_entry'], kr)}"]
    if r.get("entry_max"):
        bits[0] += f" (시가 {price(r['entry_max'], kr)} 넘으면 패스)"
    if r.get("stop_pct") is not None:
        bits.append(f"손절 -{r['stop_pct'] * 100:.0f}%")
    if rr:
        bits.append(f"손익비 {rr:.1f}")
    tag = [r["action"]]
    if r.get("ev") is not None:
        tag.append(f"기대값 {r['ev']:+.2f}R" + (" (표본 적음)" if kr else ""))
    if r.get("fv_label"):
        tag.append(r["fv_label"])
    if any(x.get("tone") == "악재" for x in (r.get("dart") or [])):
        tag.append("⚠️공시")
    return f"{head}\n  {' · '.join(bits)}\n  <i>{e(' · '.join(tag))}</i>"


US_LEV = {"QLD", "SSO", "TQQQ", "UPRO", "SPXL", "SOXL", "TNA", "UDOW", "USD", "ROM"}
US_IDX = {"SPY", "VOO", "IVV", "SPLG", "QQQ", "QQQM", "IWM", "DIA", "VTI", "RSP"}
SHELTER_SYMS = {"IEF", "XLP", "XLU", "XLV"}


def etf_kind(h):
    """보유 종목이 지수 ETF 인지: ('lev'|'idx'|'shelter'|None, 따라갈 시장 'US'|'KR')."""
    s, n = str(h.get("symbol", "")).upper(), str(h.get("name", ""))
    if s in US_LEV:
        return "lev", "US"
    if s in US_IDX:
        return "idx", "US"
    if s in SHELTER_SYMS:
        return "shelter", "US"
    if "인버스" in n:
        return None, None
    us_like = any(k in n for k in ("S&P", "나스닥", "미국"))
    if any(k in n for k in ("레버리지", "2X", "2x")):
        return "lev", "US" if us_like else "KR"
    if any(k in n for k in ("S&P500", "나스닥100", "코스피", " 200")) or n.endswith("200"):
        return "idx", "US" if us_like else "KR"
    return None, None


def todo_block(m, d, hs, st):
    """오늘 할 일 (보유 종목 + 국면 + 신규 신호). 짧게."""
    out, done = [], set()
    for h in hs:                                         # 1) 보유 종목 매도
        if h.get("level") == 2:
            when = "내일 시가 매도" if "다음 날" in str(h.get("status")) else "매도"
            why = "손절선 이탈" if "손절" in str(h.get("status")) else "거래량 실린 50일선 이탈"
            out.append(f"🔴 {when}: <b>{e(short(h['name'], 14))}</b> ({why})")
            done.add(h.get("symbol"))
    swap, back = [], []                                  # 2) 국면에 따른 지수 ETF 교체
    for h in hs:
        kind, follow = etf_kind(h)
        if kind in ("lev", "idx") and st.get(follow) == "하락장" and h.get("symbol") not in done:
            swap.append(short(h["name"], 14))
            done.add(h.get("symbol"))
        if kind == "shelter" and st.get("US") != "하락장":
            back.append(short(h["name"], 10))
    if swap:
        out.append(f"🔄 교체 (하락장): {e(', '.join(swap))} → IEF 50% + XLP·XLU·XLV 50%")
    if back:
        out.append(f"🔄 복귀 검토: {e(', '.join(back))} → 원래 지수 비율 (지수 200일선 위)")
    held = {str(h.get("symbol")) for h in hs}            # 3) 신규 매수 주문 (이미 보유한 종목 제외)
    buys = [r for r in d["candidates"] if r["market"] == m and r["action"] in BUY and str(r["symbol"]) not in held]
    buys.sort(key=lambda r: (BUY.index(r["action"]), -(r.get("ev") or 0), -(r.get("cz") or 0)))
    kr = m == "KR"
    for r in buys[:3]:
        nm = short(r["name"], 10) if kr else r["symbol"]
        mx = f" (시가 {price(r['entry_max'], kr)}↑면 패스)" if r.get("entry_max") else ""
        out.append(f"🛒 매수 주문: <b>{e(nm)}</b> {price(r['plan_entry'], kr)}{mx} · 손절 {price(r['stop'], kr)}")
    if len(buys) > 3:
        out.append(f"   외 {len(buys) - 3}건은 아래 후보 참고")
    for h in hs:                                         # 4) 지켜볼 것
        if h.get("level") == 1 and h.get("symbol") not in done:
            out.append(f"👀 관찰: {e(short(h['name'], 14))} ({e(str(h.get('status')).split('→')[0].strip())})")
    if not out:
        out = ["할 일 없음 · 보유 그대로"]
    return ["", "<b>✅ 오늘 할 일</b>"] + out


def holding_block(hs):
    """보유 종목 수익률 한 줄 요약 (할 일은 '오늘 할 일'에). 공시 악재만 따로."""
    if not hs:
        return []
    mark = {2: "🔴", 1: "🟡", 0: "🟢"}
    parts, extra = [], []
    for h in sorted(hs, key=lambda x: (-x.get("level", 0), x.get("pnl", 0))):
        if "close" not in h:
            parts.append(f"⚪{e(short(h['name'], 10))} 조회 실패")
            continue
        parts.append(f"{mark.get(h.get('level', 0), '')}{e(short(h['name'], 10))} {h['pnl']:+.0%}")
        for x in (h.get("dart") or []):
            if x.get("tone") == "악재":
                extra.append(f"📄 {e(short(h['name'], 10))} 공시 악재 {e(x['date'][5:])} {e(x['title'])}")
    return ["", "<b>💼 보유</b> " + " · ".join(parts)] + extra


def track_block(m):
    """추천 추적 (규칙대로 샀다면): 이번 세션의 체결·청산, 보유 중 R, 누적 성과."""
    import pandas as pd
    import config as C
    lg = ROOT / "track" / "signals.csv"
    if not lg.exists():
        return [], {}
    t = pd.read_csv(lg, dtype={"symbol": str})
    t = t[(t["market"] == m) & (t["taken"] == 1)]
    snap_p = ROOT / "track" / "last_status.json"
    snap = json.loads(snap_p.read_text(encoding="utf-8")) if snap_p.exists() else {}
    kr = m == "KR"
    nm = lambda r: short(r["name"], 12) if kr else r["symbol"]
    out = ["", f"<b>📒 추천 추적</b> <i>(규칙대로 샀다면 · {e(C.RULE_VERSION.split()[0])})</i>"]
    before = t["id"].map(snap.get).fillna("대기")      # 처음 보는 기록은 '대기'였던 것으로 간주
    new_in = t[(t["status"].isin(["보유", "종료"])) & (before == "대기")]
    new_out = t[(t["status"] == "종료") & before.isin(["대기", "보유"])]
    for r in new_in.itertuples():
        out.append(f"🟢 체결 <b>{e(nm(r._asdict()))}</b> {price(r.entry_px, kr)}")
    for r in new_out.itertuples():
        mk = "✅" if r.R > 0 else "❌"
        out.append(f"{mk} 청산 <b>{e(nm(r._asdict()))}</b> {r.R:+.2f}R · {e(r.exit_reason)} · {int(r.days)}일")
    hold = t[t["status"] == "보유"].sort_values("R", ascending=False)
    if len(hold):
        parts = []
        for r in hold.itertuples():
            warn = " ⚠️" if isinstance(r.exit_reason, str) and "내일" in r.exit_reason else ""
            parts.append(f"{e(nm(r._asdict()))} {r.R:+.1f}R{warn}")
        out.append("📈 보유 " + " · ".join(parts))
    wait_n = int((t["status"] == "대기").sum())
    done = t[t["status"] == "종료"]["R"].astype(float)
    ex = C.EXPECT[m]
    if len(done):
        pos, neg = done[done > 0].sum(), -done[done < 0].sum()
        out.append(f"누적 종료 {len(done)}건 · 기대값(평균) {done.mean():+.2f}R (백테스트 {ex['avgR']:+.2f}) "
                   f"· 합계 {done.sum():+.1f}R · 승률 {(done > 0).mean():.0%}")
    else:
        out.append(f"종료 거래 아직 없음 (백테스트 기대값: 거래당 {ex['avgR']:+.2f}R)")
    out.append(f"돌파 대기 {wait_n}건")
    sh = pd.read_csv(lg, dtype={"symbol": str})
    sh = sh[(sh["market"] == m) & (sh["taken"] == 0)]
    if len(sh):
        act = sh[sh["status"].isin(["보유", "종료"])]["R"].astype(float)
        s = f"지수 필터로 보류한 신호 {len(sh)}건도 따로 추적"
        if len(act):
            s += f" (체결됐다면 평균 {act.mean():+.2f}R, {len(act)}건)"
        out.append(f"<i>{e(s)}</i>")
    new_snap = dict(snap)
    new_snap.update({r.id: r.status for r in t.itertuples()})
    return out, new_snap


def market_date(d, m):
    """그 시장 최신 봉 날짜 (MM-DD), 차트 데이터에서."""
    for r in d["candidates"]:
        if r["market"] == m and r.get("chart") and r["chart"].get("d"):
            return r["chart"]["d"][-1]
    return None


def build(m=None):
    import session as S
    if m is None:
        m, key = S.current()
    else:
        key = f"{m}-?"
    day = key.split("-", 1)[1] if "?" not in key else None
    d = json.loads((ROOT / "site" / "data" / "latest.json").read_text(encoding="utf-8"))
    hp = ROOT / "results" / "holdings.json"
    hs = [h for h in (json.loads(hp.read_text(encoding="utf-8")) if hp.exists() else []) if h.get("market") == m]
    flag, title, ik, ilab = (("🇰🇷", "국장 마감", "KOSPI", "코스피") if m == "KR" else ("🇺🇸", "미장 마감", "SPY", "S&P500"))
    md = market_date(d, m)
    if day and md and md != day[5:]:
        return f"{flag} <b>{title}</b> · {day[5:].replace('-', '/')}\n오늘은 휴장이라 변경 사항이 없습니다.", {}

    import playbook as PB
    v = d["regime"].get(m, {}).get("index", {}).get(ik, {})
    above = v.get("above200")
    st = PB.stages(d["regime"])
    cur = st.get(m)
    lines = [f"{flag} <b>{title}</b> · {(md or d['date'][5:]).replace('-', '/')}",
             f"{ilab} 200일선 {'위 ▲' if above else '아래 ▼'} · 20일 {v.get('chg20', 0) * 100:+.1f}%"
             + (f" · {PB.EMOJI[cur]} {cur}" if cur else "")]
    # 국면 전환 알림 (하락장 대응 플레이북)
    sp = ROOT / "track" / "regime_state.json"
    state = json.loads(sp.read_text(encoding="utf-8-sig")) if sp.exists() else {}
    prev_st = (state.get("stage") or {}).get(m)
    if prev_st is None and ik in state and not state[ik]:          # 예전 형식(200일선 위/아래 bool) 이어받기
        prev_st = "하락장"
    if cur:
        alert = PB.transition(m, prev_st, cur)
        if alert:
            lines += [""] + alert
        elif cur == "하락장":
            lines.append(f"🛡 하락장 대응 중: 지수 부분은 {PB.SHELTER}")
        state.setdefault("stage", {})[m] = cur
        state[ik] = bool(above)
        sp.parent.mkdir(exist_ok=True)
        sp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    if m == "KR" and st.get("US") == "하락장" and cur != "하락장":
        lines.append("⚠️ 미국이 하락장: 과거 미국 하락장 기간의 80%는 한국도 하락장이었습니다. 대피 준비 확인")
    if m == "KR" and PB.even_year_caution():
        lines.append("<i>참고: 짝수해 1~9월은 과거 코스닥·코스피가 약했던 구간 (사후 발견, 규칙 아님)</i>")
    lines += todo_block(m, d, hs, st)
    lines += holding_block(hs)
    tb, snap = track_block(m)
    lines += tb

    c = [r for r in d["candidates"] if r["market"] == m]
    buy = [r for r in c if r["action"] in BUY]
    wait = [r for r in c if r["action"] in WAIT]
    key = lambda r: (BUY.index(r["action"]) if r["action"] in BUY else 9, -(r.get("ev") or 0), -(r.get("cz") or 0))
    lines += ["", "<b>🎯 매수 후보</b>"]
    if buy:
        for r in sorted(buy, key=key)[:MAX_ROWS]:
            lines += [cand(r)]
    else:
        lines.append("오늘 매수 신호 없음")
    if wait:
        lines += ["", f"<b>👀 대기 {len(wait)}</b> (지수 회복·돌파 시 후보)"]
        for r in sorted(wait, key=lambda r: (-(r.get("ev") or 0), -(r.get("cz") or 0)))[:MAX_ROWS - min(len(buy), MAX_ROWS - 2)]:
            lines += [cand(r)]
    return "\n".join(lines), snap


def fail_alert():
    """워크플로가 실패했을 때 한 줄 알림 (사이트는 이전 데이터 유지, 백업 예약이 다시 시도)."""
    import session as S
    m, key = S.current()
    run = os.environ.get("RUN_URL", "")
    step = os.environ.get("FAILED_STEP", "")
    text = (f"⚠️ <b>주도주 레이더 갱신 실패</b> · {e(key)}\n"
            f"{('실패 단계: ' + e(step) + chr(10)) if step else ''}"
            "사이트는 이전 데이터 그대로입니다. 다음 백업 예약이 자동으로 다시 시도합니다.\n"
            f"<a href=\"{e(run)}\">실행 기록 보기</a>")
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print(text)
        return
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", timeout=20, json={
        "chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True})
    print("실패 알림:", r.status_code)


def main():
    import session as S
    if "--fail" in sys.argv:
        return fail_alert()
    m = next((a for a in sys.argv[1:] if a in ("KR", "US")), None)
    text, snap = build(m)
    tok, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if "--dry" in sys.argv or not tok or not chat:
        print(text)
        return
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage", timeout=20, json={
        "chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True,
        "reply_markup": {"inline_keyboard": [[{"text": "📊 대시보드 열기", "url": SITE}]]}})
    print("텔레그램:", r.status_code, r.json().get("description", "ok"))
    r.raise_for_status()
    if snap:
        (ROOT / "track" / "last_status.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    # 실제로 보냈으면 수동 실행이어도 기록 -> 백업 예약이 같은 알림을 다시 보내지 않음 (테스트는 notify=no 로)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        S.mark(S.current()[1])


if __name__ == "__main__":
    main()
