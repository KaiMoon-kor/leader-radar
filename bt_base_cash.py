"""기본 지수 부분: 200일선 아래에서 지수(1배) 유지 vs 현금(단기국채) 전환 비교.
판정은 전날 종가 기준 (lag 1), 전환 비용 0.1%. 단기국채 수익 = ^IRX(미 13주물) / 한국은 연 2.5% 가정.
"""
import numpy as np
import pandas as pd
import yfinance as yf

import bt_portfolio as BP

pd.set_option("display.width", 200)
irx = yf.download("^IRX", start="2003-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
rows = []
for m in ("US", "KR"):
    idx = BP.index_tr(m)
    cal = idx.loc["2005-01-01":].index
    ir = idx.pct_change().reindex(cal).fillna(0)
    c = idx.reindex(cal)
    cash = (irx.reindex(cal).ffill() / 100 / 252) if m == "US" else pd.Series(0.025 / 252, index=cal)
    a200 = (c > c.rolling(200, min_periods=150).mean()).shift(1).fillna(False)
    a50 = (c > c.rolling(50).mean()).shift(1).fillna(False)
    me = c.resample("ME").last()
    m10 = (me > me.rolling(10).mean()).reindex(cal, method="ffill").shift(1).fillna(False)
    two = 2 * ir - 0.01 / 252

    def eq(w_idx, w_two=0.0):
        w_idx, w_two = pd.Series(w_idx, index=cal).astype(float), pd.Series(w_two, index=cal).astype(float)
        r = w_idx * ir + w_two * two + (1 - w_idx - w_two) * cash
        r -= (w_idx.diff().abs() + w_two.diff().abs()).fillna(0) * 0.001
        return (1 + r).cumprod()

    S = {"1배 계속 보유": eq(1.0),
         "1배, 200일선 아래 현금": eq(a200.astype(float)),
         "1배, 월말 10개월선 아래 현금": eq(m10.astype(float)),
         "2배 위 / 1배 아래 (현재)": eq(np.where(a200, 0, 1), np.where(a200, 1, 0)),
         "2배 위 / 현금 아래": eq(0, a200.astype(float)),
         "1.5배 위 / 현금 아래": eq(np.where(a200, 0.5, 0), np.where(a200, 0.5, 0)),
         "2배 (200 또는 50일선 위) / 현금": eq(0, (a200 | a50).astype(float)),
         "2배 200위 / 1배 50위만 / 현금": eq(np.where(~a200 & a50, 1, 0), a200.astype(float))}
    for name, e in S.items():
        for pname, a, b in BP.PERIODS:
            x = e.loc[a:b]
            rows.append({"시장": m, "방법": name, "구간": pname, **BP.metrics(x / x.iloc[0])})
o = pd.DataFrame(rows)
o.to_csv("results/backtest/base_cash.csv", index=False, encoding="utf-8-sig")
for per in ("2005~2014", "2015~2024", "2025~"):
    print("\n=====", per)
    print(o[o["구간"] == per].drop(columns="구간").to_string(index=False))
