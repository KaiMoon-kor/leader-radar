"""포트폴리오 전체 변동성 기준: 200일선 아래(코스피는 + 짝수해 1~9월) 대피 자산별 비교 (원화)."""
import numpy as np
import pandas as pd
import yfinance as yf

import bt_portfolio as BP

pd.set_option("display.width", 200)
px = yf.download(["IEF", "GLD", "XLP", "XLU", "XLV", "SHY", "^IRX", "KRW=X"], start="2004-01-01", auto_adjust=True, progress=False)["Close"].ffill()
rows = []
for name, s, usd in (("미국 2배", BP.index_tr("US"), True), ("코스피 2배", BP.index_tr("KR"), False)):
    cal = s.loc["2005-06-01":].index
    s = s.reindex(cal).ffill()
    fr = px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    k = lambda r: (1 + r) * (1 + fr) - 1
    a = {t: px[t].reindex(cal).ffill().pct_change().fillna(0) for t in ("IEF", "GLD", "XLP", "XLU", "XLV", "SHY")}
    uc = (px["^IRX"].reindex(cal).ffill() / 100 / 252).fillna(0)
    dfn = (a["XLP"] + a["XLU"] + a["XLV"]) / 3
    D = {"원화현금": pd.Series(0.025 / 252, index=cal), "달러현금": k(uc), "달러 단기채 SHY": k(a["SHY"]),
         "채권+방어섹터": k((a["IEF"] + dfn) / 2), "채권+금+방어섹터": k((a["IEF"] + a["GLD"] + dfn) / 3),
         "달러현금+채권+방어섹터": k((uc + a["IEF"] + dfn) / 3)}
    ir = s.pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    risk = k(lev) if usd else lev
    up = (s > s.rolling(200, min_periods=150).mean()).shift(1).fillna(False).astype(int)
    if not usd:
        up = up & ~pd.Series((cal.year % 2 == 0) & (cal.month <= 9), index=cal).astype(int)
    cost = up.diff().abs().fillna(0) * 0.001
    for n, d in D.items():
        r = pd.Series(np.where(up == 1, risk, d), index=cal) - cost
        row = {"지수": name, "대피 자산": n}
        for pn, lo, hi in BP.PERIODS[:3]:
            e = (1 + r.loc[lo:hi]).cumprod()
            m = BP.metrics(e / e.iloc[0])
            row.update({f"{pn} 변동성": m["변동성"], f"{pn} 낙폭": m["MDD"], f"{pn} 샤프": m["샤프"], f"{pn} 연수익": m["CAGR"]})
        rows.append(row)
o = pd.DataFrame(rows)
o.to_csv("results/backtest/usd_shelter2.csv", index=False, encoding="utf-8-sig")
print(o.round(2).to_string(index=False))
