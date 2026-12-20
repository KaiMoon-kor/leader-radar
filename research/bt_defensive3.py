"""금 대신 방어섹터(XLP/XLU/XLV 균등) 또는 채권(IEF) 넣기 비교 (원화 기준).
미국: 200일선 위 = 2배 80% + X 20% / 아래 = Y
코스피: 200일선 위 = 2배 / 아래·짝수해 1~9월 = Y (+주도주는 생략: 지수 부분만 비교)
"""
import numpy as np
import pandas as pd
import yfinance as yf

import bt_portfolio as BP

pd.set_option("display.width", 200)
px = yf.download(["IEF", "GLD", "XLP", "XLU", "XLV", "KRW=X"], start="2004-01-01", auto_adjust=True, progress=False)["Close"].ffill()
rows = []
for name, s, usd in (("미국", BP.index_tr("US"), True), ("코스피", BP.index_tr("KR"), False)):
    cal = s.loc["2005-06-01":].index
    s = s.reindex(cal).ffill()
    fr = px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    k = lambda r: (1 + r) * (1 + fr) - 1
    a = {t: px[t].reindex(cal).ffill().pct_change().fillna(0) for t in ("IEF", "GLD", "XLP", "XLU", "XLV")}
    A = {"금": k(a["GLD"]), "방어섹터": k((a["XLP"] + a["XLU"] + a["XLV"]) / 3), "채권": k(a["IEF"])}
    A["채권+금"] = 0.5 * A["채권"] + 0.5 * A["금"]
    A["채권+방어섹터"] = 0.5 * A["채권"] + 0.5 * A["방어섹터"]
    A["채권+금+방어섹터"] = (A["채권"] + A["금"] + A["방어섹터"]) / 3
    ir = s.pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    risk = k(lev) if usd else lev
    above = (s > s.rolling(200, min_periods=150).mean()).shift(1).fillna(False).astype(bool)
    flag = above.astype(int)
    if not usd:
        flag = flag & ~pd.Series((cal.year % 2 == 0) & (cal.month <= 9), index=cal)   # 짝수해 1~9월은 방어
    cost = flag.diff().abs().fillna(0) * 0.001
    combos = []
    if usd:
        for x in ("금", "방어섹터", "채권"):
            for y in ("채권+금", "채권", "방어섹터", "채권+방어섹터", "채권+금+방어섹터"):
                combos.append((f"위 2배80%+{x}20% / 아래 {y}", 0.8 * risk + 0.2 * A[x], A[y]))
    else:
        for y in ("채권+금", "금", "채권", "방어섹터", "채권+방어섹터", "채권+금+방어섹터"):
            combos.append((f"위 2배 / 아래·짝수해1~9월 {y}", risk, A[y]))
    for lab, up, dn in combos:
        r = pd.Series(np.where(flag == 1, up, dn), index=cal) - cost
        row = {"시장": name, "방법": lab}
        for pn, lo, hi in BP.PERIODS[:3]:
            e = (1 + r.loc[lo:hi]).cumprod()
            m = BP.metrics(e / e.iloc[0])
            row.update({f"{pn} 샤프": m["샤프"], f"{pn} 낙폭": m["MDD"], f"{pn} 연수익": m["CAGR"]})
        rows.append(row)
o = pd.DataFrame(rows)
o.to_csv("results/backtest/defensive3.csv", index=False, encoding="utf-8-sig")
print(o.round(2).to_string(index=False))
