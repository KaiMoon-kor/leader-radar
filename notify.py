"""텔레그램 알림 (Bot API 직접 호출). 폰에서 한눈에 보이도록 짧은 줄 + 굵은 글씨 + 대시보드 버튼.

환경변수 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID 가 있으면 보낸다. 없거나 --dry 면 화면에만 출력.
"""
import html
import json
import os
import re
import sys
from pathlib import Path

import requests

SITE = "https://kaimoon-kor.github.io/leader-radar/"
ROOT = Path(__file__).parent
BUY = ["매수 검토", "매수 검토(거래량 확인)", "돌파 대기"]
WAIT = ["참고용", "지수 약세 보류", "관찰"]
HOLD = ["참고용", "지수 약세 보류"]          # 1순위에 올 수 있는 비매수 상태
MAX_ROWS = 5
NARTAG = {}         # "시장:종목" -> 내러티브 배지 (site/data/latest.json narrative.tags), build()에서 채움


TIER1_MAX = 8


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def gap(r):
    return _f(r.get("plan_entry")) / _f(r.get("close")) - 1      # + 면 아직 진입가 아래


def noisy(r):
    return r["market"] == "US" and _f(r.get("vol5")) >= 1


def tiers(rows):
    """한 시장 후보를 (1순위, 2순위)로. site/index.html 의 tiers() 와 같은 규칙 — 한쪽을 바꾸면 다른 쪽도 바꿀 것."""
    step = lambda r: 0 if r["action"] in BUY else 1
    over = lambda r: _f(r.get("close")) > _f(r.get("entry_max"))
    last = lambda r: _f((r.get("contractions") or [99])[-1])
    key = lambda r: (step(r), noisy(r), last(r) if r["market"] == "KR" else abs(gap(r)))
    c = sorted([r for r in rows if r["action"] in BUY + WAIT], key=key)
    ok = [r for r in c if (step(r) == 0 and not over(r)) or (r["action"] in HOLD and gap(r) > 0 and not noisy(r))]
    ids = {id(r) for r in ok}
    rest = ok[TIER1_MAX:] + [r for r in c if id(r) not in ids]
    rest.sort(key=lambda r: (step(r), r["action"] == "관찰"))    # 안정 정렬: 같은 단계 안 순서 유지
    return ok[:TIER1_MAX], rest


def why(r):
    """진입가까지 거리 등 한 줄 이유 (사이트 카드와 같은 내용, 짧게)."""
    g = gap(r)
    if g != g:
        return ""
    s = f"진입가까지 +{g * 100:.1f}%" if g > 0 else f"진입가 {-g * 100:.1f}% 넘음"
    if _f(r.get("close")) > _f(r.get("entry_max")):
        s += "(시가 상한 초과)"
    if r["market"] == "US":
        s += " · 거래량 늘어남" if noisy(r) else " · 거래량 조용"
    return s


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
    if rr and rr == rr:   # NaN 제외 (v6 한국은 손익비 없이도 매수 후보)
        bits.append(f"손익비 {rr:.1f}")
    tag = [r["action"]] + ([why(r)] if why(r) else [])
    if r.get("ev") is not None:
        tag.append(f"기대값 {r['ev']:+.2f}R")
    if r.get("risk"):
        tag.append(f"위험 {r['risk']['grade']}등급")
    if r.get("fv_label"):
        tag.append(r["fv_label"])
    if any(x.get("tone") == "악재" for x in (r.get("dart") or [])):
        tag.append("⚠️공시")
    g = NARTAG.get(f"{r['market']}:{r['symbol']}") or []
    if g:
        tag.append("⚡" + re.sub(r"^AI \d막: ", "AI ", g[0]["title"]).split(" (")[0])
    return f"{head}\n  {' · '.join(bits)}\n  <i>{e(' · '.join(tag))}</i>"


US_LEV = {"QLD", "SSO", "TQQQ", "UPRO", "SPXL"}          # S&P500·나스닥100 레버리지만 (업종·소형주 레버리지는 지수 칸 아님)
US_IDX = {"SPY", "VOO", "IVV", "SPLG", "QQQ", "QQQM", "IWM", "DIA", "VTI", "RSP"}
SHELTER_SYMS = {"IEF", "XLP", "XLU", "XLV"}
TBILL_SYMS = {"SGOV", "BIL", "SHV"}                     # 고물가 상승 때 미국·코스피 칸 (어느 칸 몫인지는 알 수 없어 안내만)


def etf_kind(h):
    """보유 종목이 지수 ETF 인지: ('lev'|'idx'|'shelter'|None, 지수 칸 'US'|'KS'|'KQ'|None).
    지수 ETF 는 개별주 청산 규칙(손절·50일선) 대신 지수 배분 규칙을 따른다."""
    s, n = str(h.get("symbol", "")).upper(), str(h.get("name", ""))
    if s in US_LEV:
        return "lev", "US"
    if s in US_IDX:
        return "idx", "US"
    if s in SHELTER_SYMS:
        return "shelter", None
    if s in TBILL_SYMS:
        return "tbill", "US"                              # 고물가 판정은 미국·코스피 칸 공통이라 미국 칸 기준으로 안내
    if "인버스" in n:
        return None, None
    us_like = any(k in n for k in ("S&P", "나스닥", "미국"))
    kq = "코스닥" in n
    lev = any(k in n for k in ("레버리지", "2X", "2x"))
    if lev and (us_like or kq or "200" in n or "코스피" in n or n.endswith("레버리지")):
        return "lev", "US" if us_like else "KQ" if kq else "KS"
    if kq and "150" in n:
        return "idx", "KQ"
    if any(k in n for k in ("S&P500", "나스닥100", "코스피", " 200")) or n.endswith("200"):
        return "idx", "US" if us_like else "KS"
    return None, None


def index_lines(m, sleeves, prev):
    """지수 배분 칸 상태 (미국 메시지: 미국 / 한국 메시지: 코스피·코스닥). 바뀐 날은 🔄."""
    import playbook as PB
    out = []
    for k in (("US",) if m == "US" else ("KS", "KQ")):
        s = sleeves.get(k)
        if not s:
            continue
        p = (prev or {}).get(k)
        changed = p is not None and any(abs(p.get(x, 0) - s["target"][x]) > 1e-6 for x in ("i1", "i2", "sh", "tb"))
        why = " · ".join(f"{a} {b}" for a, b in s["info"].items())
        if changed:
            old = PB.describe(k, {"target": p})
            out.append(f"🔄 <b>{e(s['name'])} 지수 변경</b>: {e(old)} → <b>{e(s['text'])}</b>")
            out.append(f"   {e(s['step'])}{(' · ' + e(why)) if why else ''}")
        else:
            out.append(f"📊 {e(s['name'])} 지수: {e(s['text'])} ({e(s['step'])})")
    return out


def todo_block(m, d, hs, st, sleeves=None, prev=None):
    """오늘 할 일 (지수 배분 + 보유 종목 + 신규 신호). 짧게."""
    import playbook as PB
    out, done = [], set()
    rd = PB.rebalance_date()
    if rd:
        out.append(f"🗓 <b>{rd.month}/{rd.day}(1월 첫 거래일) 연 1회 리밸런싱</b>: 미국 · 코스피 · 코스닥 1/3씩 다시 맞추기")
    if sleeves:
        out += index_lines(m, sleeves, prev)
    for h in hs:                                         # 보유 지수 ETF: 목표와 다른 형태면 교체 안내
        kind, k = etf_kind(h)
        if kind is None:
            continue
        done.add(h.get("symbol"))
        s = (sleeves or {}).get(k) if k else None
        if not s:
            continue
        t = s["target"]
        nm = short(h["name"], 16)
        if t.get("tb", 0) >= 0.999:
            if kind != "tbill":
                out.append(f"🔄 {e(nm)} → {e(PB.TBILL)} (고물가 상승)")
        elif kind == "tbill":
            out.append(f"🔄 {e(nm)} → {e(s['text'])} (고물가 국면 끝)")
        elif t["sh"] >= 0.999:
            out.append(f"🔄 {e(nm)} → 대피 자산 (IEF 50% + XLP·XLU·XLV 50%)")
        elif kind == "lev" and t["i2"] == 0:
            out.append(f"🔄 {e(nm)} → {e(s['products'][0])} 로 교체 (지금 목표는 1배)")
        elif kind == "idx" and t["i2"] > 0 and t["i1"] == 0:
            out.append(f"🔄 {e(nm)} → {e(s['products'][1])} 로 교체 (지금 목표는 2배)")
    for h in hs:                                         # 개별주 매도 (지수 ETF 는 위 규칙만)
        if h.get("symbol") in done:
            continue
        if h.get("level") == 2:
            when = "내일 시가 매도" if "다음 날" in str(h.get("status")) else "매도"
            why = "손절선 이탈" if "손절" in str(h.get("status")) else "거래량 실린 50일선 이탈"
            out.append(f"🔴 {when}: <b>{e(short(h['name'], 14))}</b> ({why})")
            done.add(h.get("symbol"))
    held = {str(h.get("symbol")) for h in hs}            # 신규 매수 주문 (이미 보유한 종목 제외)
    one, two = tiers([r for r in d["candidates"] if r["market"] == m])
    buys = [r for r in one + two if r["action"] in BUY and str(r["symbol"]) not in held]   # 사이트와 같은 순서
    kr = m == "KR"
    for r in buys[:3]:
        nm = short(r["name"], 10) if kr else r["symbol"]
        mx = f" (시가 {price(r['entry_max'], kr)}↑면 패스)" if r.get("entry_max") else ""
        out.append(f"🛒 매수 주문: <b>{e(nm)}</b> {price(r['plan_entry'], kr)}{mx} · 손절 {price(r['stop'], kr)}")
    if len(buys) > 3:
        out.append(f"   외 {len(buys) - 3}건은 대시보드 참고")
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


NARR_EVERY = 14     # 내러티브 목록 점검 알림 주기(일). 사용자가 받고 Claude에게 점검을 요청 (2026-12-21 사용자 지시)


def narrative_reminder(m, state, today=None):
    """국장 알림에 2주마다 한 번: 마지막 점검(story.REVIEWED) 또는 마지막 알림에서 14일이 지났으면."""
    if m != "KR":
        return None
    import datetime as dt
    import story
    today = today or dt.date.today()
    reviewed = dt.date.fromisoformat(story.REVIEWED)
    last = state.get("narr_reminded")
    since = max(reviewed, dt.date.fromisoformat(last)) if last else reviewed
    if (today - since).days < NARR_EVERY:
        return None
    if os.environ.get("GITHUB_ACTIONS") == "true":      # 실제 실행에서만 기록 (테스트 출력은 기록 안 함)
        state["narr_reminded"] = today.isoformat()
    return (f"🗺 <b>내러티브 점검 차례</b> · 마지막 점검 {reviewed:%m/%d} ({(today - reviewed).days}일 전)\n"
            "Claude에게 '내러티브 점검해줘'라고 요청하세요. 업종 신호와 새 전망을 보고 목록 수정안을 드립니다.")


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
    flag, title, ik, ilab = (("🇰🇷", "국장 마감", "KOSPI", "코스피") if m == "KR" else ("🇺🇸", "미장 마감", "SPY", "S&P500(SPY)"))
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
    g = d.get("stock_gate") or {}
    if m == "US" and g.get("above200") is not True:      # 개별주 매수 보류 이유 (지수 배분은 SPY 기준이라 서로 다를 수 있음)
        lines.append("⛔ 개별주 신규 매수 보류: " + (f"S&P500 지수가 200일선보다 {abs(g['pct']) * 100:.1f}% 아래"
                                            if g.get("above200") is False else "S&P500 지수 확인 불가"))
    ref = bool(((d.get("rules") or {}).get("ref_only") or {}).get(m))
    if ref:
        lines.append(f"🔬 {'미국' if m == 'US' else '한국'} 개별주 규칙 재검증 중: 아래 종목은 참고용, 매수 주문 없음")
    # 국면 전환 알림 (하락장 대응 플레이북)
    sp = ROOT / "track" / "regime_state.json"
    state = json.loads(sp.read_text(encoding="utf-8-sig")) if sp.exists() else {}
    prev_st = (state.get("stage") or {}).get(m)
    if prev_st is None and ik in state and not state[ik]:          # 예전 형식(200일선 위/아래 bool) 이어받기
        prev_st = "하락장"
    sleeves = (d.get("playbook") or {}).get("sleeves") or {}
    prev_targets = state.get("sleeves") or {}
    if cur:
        alert = PB.transition(m, prev_st, cur)
        if alert:
            lines += [""] + alert
        state.setdefault("stage", {})[m] = cur
        state[ik] = bool(above)
    lines += todo_block(m, d, hs, st, sleeves, prev_targets)
    if sleeves:                                          # 오늘 목표를 기억 (다음 알림에서 바뀐 것만 🔄)
        for k in (("US",) if m == "US" else ("KS", "KQ")):
            if k in sleeves:
                state.setdefault("sleeves", {})[k] = sleeves[k]["target"]
    rem = narrative_reminder(m, state)
    if rem:
        lines += ["", rem]
    sp.parent.mkdir(exist_ok=True)
    sp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    lines += holding_block(hs)
    tb, snap = track_block(m)
    lines += tb

    c = [r for r in d["candidates"] if r["market"] == m]
    one, two = tiers(c)                                  # 사이트 후보 탭과 같은 단계·순서
    buy = [r for r in one + two if r["action"] in BUY]
    hold = [r for r in one if r["action"] not in BUY]
    rest = [r for r in two if r["action"] not in BUY]
    NARTAG.clear()
    NARTAG.update((d.get("narrative") or {}).get("tags") or {})
    lines += ["", "<b>🎯 매수 후보</b>"]
    if buy:
        lines += [cand(r) for r in buy[:MAX_ROWS]]
        if len(buy) > MAX_ROWS:
            lines.append(f"외 {len(buy) - MAX_ROWS}개는 대시보드")
    else:
        lines.append("재검증 중이라 매수 신호를 내지 않습니다" if ref else "오늘 매수 신호 없음")
    if hold:
        lines += ["", f"<b>👀 1순위 {'참고' if ref else '대기'} {len(hold)}</b> ({'재검증 중, 매수 신호 아님' if ref else '지수 회복 시 먼저 볼 종목, 지금은 매수 보류'})"]
        lines += [cand(r) for r in hold[:MAX_ROWS]]
        if len(hold) > MAX_ROWS:
            lines.append(f"외 {len(hold) - MAX_ROWS}개는 대시보드")
    ex = [short(r["name"], 8) for r in c if r["action"] == "위험 제외"]
    if ex:
        lines += ["", f"<b>⚠️ 코스피 위험 4·5등급 제외 {len(ex)}</b> " + e(", ".join(ex[:6])) + (" 등" if len(ex) > 6 else "")]
    off = [short(r["name"], 8) for r in c if r["action"] == "코스닥 쉬는 기간"]
    if off:
        lines += ["", f"<b>⏸ 코스닥 쉬는 기간이라 안 사는 종목 {len(off)}</b> " + e(", ".join(off[:6])) + (" 등" if len(off) > 6 else "")]
    if rest:
        nm = [short(r["name"], 8) if r["market"] == "KR" else r["symbol"] for r in rest[:8]]
        lines += ["", f"<b>{'2순위' if hold else '지켜보기'} {len(rest)}</b> " + e(", ".join(nm)) + (" 등" if len(rest) > 8 else "")]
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
