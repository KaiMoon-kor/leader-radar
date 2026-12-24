"""주도주 스크리너. 실행: .venv\\Scripts\\python.exe screen.py [kr|us|all]"""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as A
import config as C
import data as D

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)


def regime(idx: dict, prices: dict) -> dict:
    """시장 환경: 지수 추세 + 시장 폭."""
    out = {}
    for name, d in idx.items():
        c = d["Close"]
        out[name] = {"close": float(c.iloc[-1]),
                     "above50": bool(c.iloc[-1] > c.rolling(50).mean().iloc[-1]),
                     "above200": bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1]),
                     "chg20": float(c.iloc[-1] / c.iloc[-21] - 1)}
    above50 = nh = nl = tot = 0
    for d in prices.values():
        if len(d) < 252:
            continue
        c = d["Close"]
        tot += 1
        above50 += c.iloc[-1] > c.iloc[-50:].mean()
        nh += d["High"].iloc[-1] >= d["High"].iloc[-252:].max()
        nl += d["Low"].iloc[-1] <= d["Low"].iloc[-252:].min()
    out["breadth"] = {"pct_above50": above50 / max(tot, 1), "new_highs": int(nh),
                      "new_lows": int(nl), "universe": tot}
    ups = sum(v["above50"] + v["above200"] for k, v in out.items() if k != "breadth")
    n_idx = len(idx) * 2
    b = out["breadth"]["pct_above50"]
    score = 0.6 * ups / n_idx + 0.4 * min(b / 0.6, 1)
    out["score"] = round(15 * score, 1)  # 내러티브 '시장 환경' 15점 만점
    return out


def screen(market: str) -> dict:
    if market == "kr":
        lst = D.kr_listing()
        mc = pd.to_numeric(lst["Marcap"], errors="coerce")
        if mc.notna().mean() >= 0.5:
            lst = lst[mc >= C.KR_MIN_MCAP]
            prices = D.kr_prices(lst["Code"].tolist())
        else:
            # KRX 목록에 시세가 빈 날(종가 '-'): 전 종목 가격을 받고 시총 = 상장주식수 × 최근 종가로 계산
            print("경고: KRX 목록 시가총액 없음 -> 상장주식수 × 종가로 계산")
            prices = D.kr_prices(lst["Code"].tolist())
            stocks = pd.to_numeric(lst.set_index("Code")["Stocks"], errors="coerce")
            lst = lst.copy()
            lst["Marcap"] = lst["Code"].map(lambda c: float(prices[c]["Close"].iloc[-1] * stocks.get(c, np.nan))
                                            if c in prices else np.nan)
            lst = lst[lst["Marcap"] >= C.KR_MIN_MCAP]
            prices = {c: prices[c] for c in lst["Code"] if c in prices}
            print("시총 필터 통과:", len(lst))
        idx = D.kr_index()
        meta = lst.set_index("Code")
        name = lambda s: meta.at[s, "Name"]
        sector = lambda s: (meta.at[s, "Industry"] if pd.notna(meta.at[s, "Industry"]) else "기타")
        liquid = {s: d for s, d in prices.items()
                  if len(d) >= 60 and (d["Close"] * d["Volume"]).iloc[-20:].mean() >= C.KR_MIN_VALUE}
        mcap = meta["Marcap"].to_dict()
    else:
        lst = D.us_listing()
        prices = D.us_prices(lst["Symbol"].tolist())
        idx = D.us_index()
        meta = lst.set_index("Symbol")
        name = lambda s: meta.at[s, "Name"]
        sector = lambda s: str(meta.at[s, "Industry"] if pd.notna(meta.at[s, "Industry"]) else "").strip() or "기타"   # 업종명이 빈칸인 종목 있음 (APP 등)
        liquid = {s: d for s, d in prices.items()
                  if len(d) >= 60 and (d["Close"] * d["Volume"]).iloc[-20:].mean() >= C.US_MIN_DOLLAR_VOL}
        mcap = {}

    # 상대강도 백분위 (시장별)
    rs = pd.Series({s: A.rs_raw(d["Close"]) for s, d in liquid.items()}).dropna()
    rs_pct = rs.rank(pct=True) * 100

    # 섹터 강도: 섹터 평균 RS 백분위 -> 섹터 순위 백분위
    sec = pd.DataFrame({"rs": rs_pct, "sector": [sector(s) for s in rs_pct.index]})
    sec_stat = sec.groupby("sector")["rs"].agg(["mean", "count"])
    sec_stat = sec_stat[sec_stat["count"] >= 3]
    sec_stat["rank_pct"] = sec_stat["mean"].rank(pct=True) * 100
    lead_count = sec[sec["rs"] >= C.RS_MIN].groupby("sector").size()

    reg = regime(idx, liquid)
    rows = []
    for s in rs_pct[rs_pct >= C.RS_MIN].index:
        d = liquid[s]
        tt = A.trend_template(d)
        if not tt["ok"]:
            continue
        base = A.analyze_base(d)
        if base is None:
            continue
        hist_high = float(d["High"].max())
        rr = A.risk_reward(base, tt["hi52"], hist_high, cap=C.RR_TARGET_CAP[market.upper()])
        sc = sector(s)
        rows.append({
            "market": market.upper(), "symbol": s, "name": name(s), "sector": sc,
            "close": float(d["Close"].iloc[-1]), "rs": round(float(rs_pct[s]), 1),
            "sector_rank": round(float(sec_stat["rank_pct"].get(sc, np.nan)), 1),
            "sector_leaders": int(lead_count.get(sc, 0)),
            "pct_from_high": round(tt["pct_from_high"] * 100, 1),
            "new_high_zone": bool(base["pivot"] >= hist_high * 0.98),
            "mcap": mcap.get(s),
            "grade": A.grade(base),
            **base, **rr,
            "rr_now": (A.rr_from(float(d["Close"].iloc[-1]), rr["stop"], rr["target1"])
                       if d["Close"].iloc[-1] > base["pivot"] else np.nan),
        })
    df = pd.DataFrame(rows)
    if market == "us" and len(df):
        caps = D.us_market_caps(df["symbol"].tolist())
        df["mcap"] = df["symbol"].map(caps)
        if df["mcap"].notna().mean() < 0.5:   # 야후 시총 조회 장애: 전부 지우지 말고 필터를 건너뜀 (거래대금 필터는 이미 통과)
            print("경고: 시가총액 조회 실패", int(df["mcap"].isna().sum()), "/", len(df), "-> 시총 필터 생략")
        else:
            df = df[df["mcap"].fillna(0) >= C.US_MIN_MCAP]
    return {"bar_date": bar_date(idx, liquid), "regime": reg, "candidates": df, "sectors": sec_stat.sort_values("rank_pct", ascending=False)}


DATES = Path(__file__).parent / "track" / "data_dates.json"   # 시장별 마지막으로 쓴 봉 날짜 (워크플로가 커밋)


def bar_date(idx, prices):
    """이번에 받은 시세의 기준일: 지수 마지막 봉과 종목 대다수의 마지막 봉 중 이른 쪽."""
    stocks = pd.Series([d.index[-1] for d in prices.values() if len(d)]).mode().iloc[-1]
    return min(pd.Timestamp(stocks), pd.Timestamp(next(iter(idx.values())).index[-1])).strftime("%Y-%m-%d")


def check_date(m, new):
    """이미 쓴 날짜보다 옛 시세면(야후가 최근 봉을 비워 줄 때가 있음) 알림 대상 시장은 중단해 이전 사이트를 유지한다.
    다른 시장이면 그 시장 알림까지 막지 않도록 경고만 남긴다 (화면에 시장별 기준일이 표시됨)."""
    old = json.loads(DATES.read_text(encoding="utf-8")) if DATES.exists() else {}
    if new < old.get(m, ""):
        msg = f"{m} 시세가 뒤로 감: 받은 것 {new} < 이미 쓴 것 {old[m]}"
        if os.environ.get("FORCE_SESSION", "") in (m, ""):
            raise RuntimeError(msg + " - 이전 사이트 유지")
        print("경고:", msg)
        return
    old[m] = new
    DATES.write_text(json.dumps(old), encoding="utf-8")


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    today = dt.date.today().isoformat()
    for m in (["kr", "us"] if which == "all" else [which]):
        r = screen(m)
        check_date(m.upper(), r["bar_date"])
        if m == "us":                      # 개별주 신규 매수 기준 (v6.1): SPY 가 아니라 S&P500 지수
            r["regime"]["stock_gate"] = D.stock_gate(r["bar_date"])
        print(m.upper(), "시세 기준일", r["bar_date"])
        df = r["candidates"]
        df.to_csv(OUT / f"{today}_{m}_candidates.csv", index=False, encoding="utf-8-sig")
        (OUT / f"{today}_{m}_regime.json").write_text(
            json.dumps(r["regime"], ensure_ascii=False, indent=1, default=float), encoding="utf-8")
        r["sectors"].head(20).to_csv(OUT / f"{today}_{m}_sectors.csv", encoding="utf-8-sig")
        print(f"\n=== {m.upper()} 주도주 후보 {len(df)}개 ===")
        print(json.dumps(r["regime"], ensure_ascii=False, default=float))
        if len(df):
            cols = ["symbol", "name", "sector", "rs", "state", "is_vcp", "contractions",
                    "pivot", "close", "stop_pct", "rr", "rr_now"]
            print(df.sort_values("rs", ascending=False)[cols].head(40).to_string())


if __name__ == "__main__":
    main()
