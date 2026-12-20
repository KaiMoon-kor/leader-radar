"""미국 하락장(S&P500<200일선) 때 한국도 하락장인지, 그때 달러가 어떻게 움직였는지 + 방어 자산 변동성 순위 (원화 기준)."""
import numpy as np
import pandas as pd
import yfinance as yf
import FinanceDataReader as fdr

pd.set_option("display.width", 200)
px = yf.download(["^GSPC", "IEF", "GLD", "XLP", "XLU", "XLV", "SHY", "^IRX", "KRW=X"], start="2004-01-01",
                 auto_adjust=True, progress=False)["Close"].ffill()
ks = fdr.DataReader("KS11", "2004-01-01")["Close"]
kq = fdr.DataReader("KQ11", "2004-01-01")["Close"]
cal = ks.loc["2005-06-01":"2026-11"].index
g = px["^GSPC"].reindex(cal).ffill()
f = px["KRW=X"].reindex(cal).ffill()
below = lambda s: (s < s.rolling(200, min_periods=150).mean())
gb = below(px["^GSPC"]).reindex(cal).ffill().astype(bool)
kb = below(ks).reindex(cal).astype(bool)
qb = below(kq).reindex(cal).astype(bool)
print(f"미국 하락장 비율 {gb.mean():.0%} | 그중 코스피도 하락장 {kb[gb].mean():.0%}, 코스닥도 하락장 {qb[gb].mean():.0%}")
print(f"미국 상승장일 때 코스피 하락장 {kb[~gb].mean():.0%}")
fr, kr, qr = f.pct_change(), ks.reindex(cal).pct_change(), kq.reindex(cal).pct_change()
ann = lambda r: (1 + r).prod() ** (252 / max(len(r), 1)) - 1
print(f"미국 하락장 기간 연율: 달러/원 {ann(fr[gb]):+.1%}, 코스피 {ann(kr[gb]):+.1%}, 코스닥 {ann(qr[gb]):+.1%}")
print(f"미국 상승장 기간 연율: 달러/원 {ann(fr[~gb]):+.1%}, 코스피 {ann(kr[~gb]):+.1%}, 코스닥 {ann(qr[~gb]):+.1%}")
print(f"코스피 하락일(-2% 이하) 날 달러/원 평균 {fr[kr <= -0.02].mean():+.2%}, 상관(코스피, 달러/원) {kr.corr(fr):.2f}")

k = lambda r: (1 + r) * (1 + fr.fillna(0)) - 1
a = {t: px[t].reindex(cal).ffill().pct_change().fillna(0) for t in ("IEF", "GLD", "XLP", "XLU", "XLV", "SHY")}
uc = (px["^IRX"].reindex(cal).ffill() / 100 / 252).fillna(0)
D = {"원화현금": pd.Series(0.025 / 252, index=cal), "달러현금": k(uc), "단기채 SHY": k(a["SHY"]), "중기채 IEF": k(a["IEF"]),
     "금": k(a["GLD"]), "방어섹터": k((a["XLP"] + a["XLU"] + a["XLV"]) / 3)}
D["채권+금"] = (D["중기채 IEF"] + D["금"]) / 2
D["채권+방어섹터"] = (D["중기채 IEF"] + D["방어섹터"]) / 2
D["채권+금+방어섹터"] = (D["중기채 IEF"] + D["금"] + D["방어섹터"]) / 3
D["달러현금+채권+방어섹터"] = (D["달러현금"] + D["중기채 IEF"] + D["방어섹터"]) / 3
rows = []
for n, r in D.items():
    r = r.fillna(0)
    e = (1 + r).cumprod()
    rows.append({"자산(원화 기준)": n, "변동성 전체": r.std() * np.sqrt(252), "미국하락장 때 변동성": r[gb].std() * np.sqrt(252),
                 "미국하락장 때 연수익": ann(r[gb]), "전체 연수익": ann(r), "최대낙폭": (e / e.cummax() - 1).min()})
o = pd.DataFrame(rows).sort_values("미국하락장 때 변동성")
o.to_csv("results/backtest/usd_shelter.csv", index=False, encoding="utf-8-sig")
print(o.round(3).to_string(index=False))
