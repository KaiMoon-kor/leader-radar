"""주도주 레이더 전체 규칙(v5) 최대 기간 백테스트 (bt3_data: 미국 1962~, 한국 1990~ 상폐 포함).

신호·진입·청산 로직은 bt2.run_stock 그대로 (추세 조건 + RS 80 + 베이스/피벗 3% 이내 + 피벗 +0.2% 주문,
5일 안 체결, 손절 / 거래량 실린 50일선 이탈 청산).
v5 매수 규칙: 등급 C 제외, RS ≥ 80, 피벗 −3% 이내
  미국: 손익비(캡 없음) ≥ 3, S&P500 200일선 위, cz(마지막 수축 ÷ ATR%) ≥ 1.77
  한국: 손익비(2년 고점 캡) ≥ 3, 마지막 수축 ≤ 8%, 코스피 200일선 아래면 리스크 절반
계좌: 1회 리스크 1% (한국 하락장 0.5%), 종목당 25% 이하, 현금 안에서. 같은 날 신호는 RS 순.

장기 구간을 위해 바꾼 것: 거래대금 하한(미국 $20M, 한국 50억)은 오늘 기준이라
과거에는 '그날 전 종목 거래대금 중앙값 ÷ 최근 중앙값' 비율로 낮춰 적용한다 (같은 상대 위치).

사용: python bt3.py run [KR|US]   -> out/bt3_trades_*.pkl
      python bt3.py report         -> 구간별 성과 표 + results/backtest/bt3_*.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from backtest import COST
from bt_analyze import OUT
from bt2 import MIN_VAL, run_stock

RES = OUT
PERIODS = {
    "US": [("1965~1984", "1965", "1984"), ("1985~2004", "1985", "2004"), ("2005~2014", "2005", "2014"),
           ("2015~2024", "2015", "2024"), ("2025~", "2025", "2100"), ("전체", "1965", "2100")],
    "KR": [("1991~2004*", "1991", "2004"), ("2005~2014", "2005", "2014"), ("2015~2024", "2015", "2024"),
           ("2025~", "2025", "2100"), ("전체 2005~", "2005", "2100")],
}


def _index_close(m):
    import bt3_data as B3
    ix = B3.indices()
    return ix["GSPC" if m == "US" else "KOSPI"]["Close"].astype("float64")


def run(markets):
    import bt3_data as B3
    for mkt in markets:
        t0 = time.time()
        stocks = B3.kr_full() if mkt == "KR" else B3.us_full()
        c = _index_close(mkt)
        regime = (c > c.rolling(200).mean()).astype(float)
        close = pd.DataFrame({s: d["Close"] for s, d in stocks.items()}).astype("float32")
        vol = pd.DataFrame({s: d["Volume"] for s, d in stocks.items()}).astype("float32")
        dv = (close * vol).rolling(20, min_periods=15).mean()
        del vol
        # 거래대금 하한을 시대에 맞게: 전 종목 중앙값의 1년 평균 비율
        med = dv.median(axis=1).rolling(250, min_periods=20).mean()
        scale = (med / med.iloc[-250:].mean()).clip(upper=1.0)
        thr = MIN_VAL[mkt] * scale
        ok = dv.ge(thr, axis=0)
        del dv
        raw = 0.4 * (close / close.shift(63) - 1) + 0.2 * (close / close.shift(126) - 1) + \
            0.2 * (close / close.shift(189) - 1) + 0.2 * (close / close.shift(252) - 1)
        raw = raw.where(ok)
        del close, ok
        cnt = raw.notna().sum(axis=1)
        pct = raw.rank(axis=1, pct=True) * 100
        pct[cnt < 30] = np.nan
        del raw
        print(mkt, "종목", len(stocks), "| RS 계산 가능 첫날", cnt[cnt >= 30].index[0].date(),
              f"| {time.time() - t0:.0f}s", flush=True)
        jobs = [(s, mkt, df, pct[s].dropna().to_dict(), regime, c) for s, df in stocks.items()
                if pct[s].max() >= 80]
        del pct
        print(mkt, "RS80 경험 종목", len(jobs), flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=12) as ex:
            for k, tr in enumerate(ex.map(run_stock, jobs, chunksize=8)):
                rows += tr
                if k % 500 == 0:
                    print(mkt, k, len(rows), f"{time.time() - t0:.0f}s", flush=True)
        t = pd.DataFrame(rows)
        t.to_pickle(OUT / f"bt3_trades_{mkt}.pkl")
        print(mkt, "저장", len(t), f"{time.time() - t0:.0f}s", flush=True)


def v5(m):
    t = pd.read_pickle(OUT / f"bt3_trades_{m}.pkl")
    for c in ("entry_date", "exit_date", "sig_date"):
        t[c] = pd.to_datetime(t[c])
    base = (t["grade"] != "C") & (t["rs"] >= 80) & (t["dist"] >= -0.03)
    if m == "US":
        rule = base & (t["rr_unc"] >= 3) & (t["regime"] == 1) & ((t["last_contr"] / (t["atrp"] * 100)) >= 1.77)
    else:
        rule = base & (t["last_contr"] <= 8)   # v6: 한국 손익비 필터 제거 (v5 는 + rr_cap >= 3)
    return t, t[rule].sort_values(["entry_date", "rs"], ascending=[True, False])


def trade_stats(t):
    r = t["R_E5"]
    if len(r) == 0:
        return {"거래": 0}
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    se = r.std() / np.sqrt(len(r)) if len(r) > 1 else np.nan
    return {"거래": len(r), "평균R": round(r.mean(), 2), "t값": round(r.mean() / se, 1) if se else np.nan,
            "승률%": round((r > 0).mean() * 100, 1), "PF": round(pos / neg, 2) if neg > 0 else np.nan,
            "합계R": round(r.sum(), 0), "평균보유일": int(t["days_E5"].mean())}


def portfolio(m, t, prices, idx_close):
    """1% 리스크 계좌. 남는 돈은 현금(0%). 일별 평가."""
    cal = idx_close.loc[t["entry_date"].min() - pd.Timedelta(days=5):].index
    above = (idx_close > idx_close.rolling(200).mean()).reindex(cal).fillna(False).values
    paths = []
    for r in t.itertuples():
        d = prices.get(r.sym)
        if d is None:
            continue
        c = d["Close"].astype(float).reindex(cal).ffill()
        seg = c.loc[r.entry_date:r.exit_date] / r.entry_px
        if len(seg) == 0:
            continue
        seg.iloc[-1] = r.exit_px / r.entry_px * (1 - COST[m])
        paths.append((cal.searchsorted(seg.index[0]), seg.values, r.stop_pct))
    starts = {}
    for k, p in enumerate(paths):
        starts.setdefault(p[0], []).append(k)
    cash, hist, open_ = 1.0, [], []
    for i in range(len(cal)):
        eq = cash + sum(a * paths[k][1][j] for k, a, j in open_)
        rk = 0.01 * (0.5 if (m == "KR" and not above[i]) else 1.0)
        for k in starts.get(i, []):
            amt = min(eq * rk / paths[k][2], eq * 0.25, cash)
            if amt < eq * 0.02:
                continue
            cash -= amt
            open_.append([k, amt, 0])
        still = []
        for k, a, j in open_:
            v = paths[k][1]
            if j == len(v) - 1:
                cash += a * v[j]
            else:
                still.append([k, a, j + 1])
        open_ = still
        hist.append(cash + sum(a * paths[k][1][j - 1] for k, a, j in open_ if j > 0))
    return pd.Series(hist, index=cal)


def metrics(eq):
    eq = eq.dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    r = eq.pct_change().dropna()
    vol = r.std() * np.sqrt(252)
    return {"연수익%": round(((eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1) * 100, 1),
            "MDD%": round((eq / eq.cummax() - 1).min() * 100, 0),
            "샤프": round(r.mean() * 252 / vol, 2) if vol > 0 else np.nan}


def report():
    import bt3_data as B3
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    meta = B3.kr_meta()
    rows, prow = [], []
    for m in ("US", "KR"):
        allt, t = v5(m)
        prices = B3.us_full() if m == "US" else B3.kr_full()
        ic = _index_close(m)
        if m == "KR":
            t = t.assign(delisted=t["sym"].map(meta["delisted"]).notna())
        print(f"\n===== {'미국' if m == 'US' else '한국'}: 전체 셋업 {len(allt)}건 → v5 통과 {len(t)}건 "
              f"(첫 신호 {t['sig_date'].min().date()}) =====")
        eq = portfolio(m, t, prices, ic)
        for pn, lo, hi in PERIODS[m]:
            s = t[(t["entry_date"] >= lo) & (t["entry_date"] <= f"{hi}-12-31")]
            st = trade_stats(s)
            if m == "KR":
                st["상폐종목 거래"] = int(s["delisted"].sum())
            e = eq.loc[lo:f"{hi}-12-31"]
            i = ic.loc[lo:f"{hi}-12-31"]
            pm = metrics(e) if len(e) > 50 else {}
            im = metrics(i) if len(i) > 50 else {}
            sa = allt[(allt["entry_date"] >= lo) & (allt["entry_date"] <= f"{hi}-12-31")]
            ref = trade_stats(sa)
            rows.append({"시장": m, "구간": pn, **st, "참고: 필터 전 셋업": ref.get("거래"), "필터 전 평균R": ref.get("평균R")})
            prow.append({"시장": m, "구간": pn, **{"전략 " + k: v for k, v in pm.items()},
                         **{"지수 " + k: v for k, v in im.items()}})
        # 연도별
        y = t.groupby(t["entry_date"].dt.year)["R_E5"].agg(["count", "mean"]).round(2)
        y.to_csv(RES / f"bt3_yearly_{m}.csv", encoding="utf-8-sig")
        neg = (y["mean"] < 0).sum()
        print(f"연도별 평균R 음수인 해: {neg}/{len(y)}")
    a, b = pd.DataFrame(rows), pd.DataFrame(prow)
    print("\n[거래 성과] (R = 손절폭 대비 배수, 비용 차감)")
    print(a.to_string(index=False))
    print("\n[계좌 성과] 1회 리스크 1%, 남는 돈 현금 0% / 지수는 가격지수(배당 제외)")
    print(b.to_string(index=False))
    a.to_csv(RES / "bt3_trades_summary.csv", index=False, encoding="utf-8-sig")
    b.to_csv(RES / "bt3_portfolio_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"]:
        run(sys.argv[2:] or ["KR", "US"])
    else:
        report()
