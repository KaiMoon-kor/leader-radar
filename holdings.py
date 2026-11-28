"""보유 종목 관리: 시스템 청산 규칙(손절 -8% / 종가 50일선 이탈)으로 상태 판정.

보유 목록은 공개 저장소에 두지 않는다.
- GitHub Actions: 시크릿 HOLDINGS (JSON)
- PC: holdings.json (gitignore)
형식: [{"market": "US", "symbol": "MRNA", "name": "모더나", "buy": 213}, ...]
"""
import json
import os
from pathlib import Path

import pandas as pd

import config as C

LOCAL = Path(__file__).parent / "holdings.json"
OUT = Path(__file__).parent / "results" / "holdings.json"


def load():
    s = os.environ.get("HOLDINGS")
    if s:
        try:
            return json.loads(s.lstrip("﻿"))
        except json.JSONDecodeError as e:
            print("HOLDINGS 시크릿 형식 오류:", e)
            return []
    if LOCAL.exists():
        return json.loads(LOCAL.read_text(encoding="utf-8"))
    return []


def prices(h):
    import FinanceDataReader as fdr
    import yfinance as yf
    start = (pd.Timestamp.today() - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    if h["market"] == "KR":
        return fdr.DataReader(h["symbol"], start)
    return yf.download(h["symbol"], start=start, auto_adjust=True, progress=False, multi_level_index=False)


def status(h):
    d = prices(h)
    c = d["Close"].dropna()
    close, buy = float(c.iloc[-1]), float(h["buy"])
    sma50 = float(c.rolling(50).mean().iloc[-1])
    vol = d["Volume"].astype(float)
    vol_ok = float(vol.iloc[-1]) >= float(vol.rolling(50).mean().iloc[-1])
    stop = h.get("stop") or buy * (1 - C.MAX_STOP_PCT)
    pnl = close / buy - 1
    gap50 = close / sma50 - 1
    if close <= stop:
        st, lvl = "손절선 이탈 → 매도 검토", 2
    elif close < sma50 and vol_ok:
        st, lvl = "거래량 실린 50일선 이탈 → 다음 날 매도 검토", 2
    elif close < sma50:
        st, lvl = "50일선 아래지만 거래량 적음 → 관찰 (거래량 실리면 매도)", 1
    elif gap50 < 0.03:
        st, lvl = "50일선 근접 (3% 이내) 주의", 1
    else:
        st, lvl = "보유 유지", 0
    return {**h, "close": close, "pnl": pnl, "stop": stop, "sma50": sma50, "gap50": gap50,
            "status": st, "level": lvl, "date": str(c.index[-1].date())}


def main():
    hs = load()
    out = []
    for h in hs:
        try:
            out.append(status(h))
        except Exception as e:
            out.append({**h, "status": f"시세 조회 실패: {e}", "level": 1})
    import dart
    disc = dart.flags([h["symbol"] for h in hs if h["market"] == "KR"])
    for r in out:
        r["dart"] = disc.get(r["symbol"])
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, default=str), encoding="utf-8")
    for r in out:
        kr = r["market"] == "KR"
        f = (lambda v: f"{v:,.0f}") if kr else (lambda v: f"${v:,.2f}")
        if "close" in r:
            print(f"{r['name']}: {f(r['close'])} ({r['pnl']:+.1%}) 50일선 {f(r['sma50'])} 손절 {f(r['stop'])} → {r['status']}")
        else:
            print(r["name"], r["status"])


if __name__ == "__main__":
    main()
