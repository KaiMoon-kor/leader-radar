"""200일선 아래일 때 '현금' 대신 무엇을 들까 + 비중 조절.
위험자산 판정: 해당 지수 > 200일선 (전날 기준). 위면 지수(미국 2배 / 한국 1배), 아래면 대안 자산.
대안: 원화현금 2.5% / 달러현금(IRX+환율) / 중기국채 IEF / 장기국채 TLT / 금 GLD / IEF+GLD 반반 /
      '방어 모멘텀' = IEF·GLD·달러현금 중 최근 6개월 수익 가장 높은 것 / 지수 50% + 현금 50%.
모든 수익률은 원화 기준(사용자는 원화 투자자). 미국은 달러 기준도 같이 출력. 전환 비용 0.1%.
"""
import numpy as np
import pandas as pd
import yfinance as yf
import FinanceDataReader as fdr

import bt_portfolio as BP

pd.set_option("display.width", 220)
px = yf.download(["IEF", "TLT", "GLD", "^IRX", "KRW=X"], start="2004-01-01", auto_adjust=True, progress=False)["Close"]
fx = px["KRW=X"].ffill()
usd_cash = px["^IRX"].ffill() / 100 / 252
RISK = {"미국 S&P500 (2배 위)": (BP.index_tr("US"), 2.0, True),
        "코스피200 (1배 위)": (BP.index_tr("KR"), 1.0, False),
        "코스닥 (1배 위)": (fdr.DataReader("KQ11", "2003-01-01")["Close"], 1.0, False)}
rows = []
for rname, (s, L, is_usd) in RISK.items():
    cal = s.loc["2005-06-01":].index
    s = s.reindex(cal).ffill()
    f = fx.reindex(cal).ffill()
    fr = f.pct_change().fillna(0)
    above = (s > s.rolling(200, min_periods=150).mean()).shift(1).fillna(False).astype(bool)
    ir = s.pct_change().fillna(0)
    risk = (L * ir - (L - 1) * 0.01 / 252)
    if is_usd:
        risk_krw = (1 + risk) * (1 + fr) - 1
    else:
        risk_krw = risk
    def usd_asset_krw(r):            # 달러 자산 → 원화 수익률
        return (1 + r) * (1 + fr) - 1
    a = {k: px[k].reindex(cal).ffill().pct_change().fillna(0) for k in ("IEF", "TLT", "GLD")}
    uc = usd_cash.reindex(cal).ffill().fillna(0)
    D = {"원화현금": pd.Series(0.025 / 252, index=cal), "달러현금": usd_asset_krw(uc),
         "중기국채 IEF": usd_asset_krw(a["IEF"]), "장기국채 TLT": usd_asset_krw(a["TLT"]),
         "금 GLD": usd_asset_krw(a["GLD"]), "IEF+금 반반": usd_asset_krw(0.5 * a["IEF"] + 0.5 * a["GLD"])}
    # 방어 모멘텀: 원화 기준 6개월(126일) 누적수익 최고 자산 (전날 기준)
    cand = pd.DataFrame({"IEF": D["중기국채 IEF"], "GLD": D["금 GLD"], "USD": D["달러현금"]})
    mom = (1 + cand).rolling(126).apply(np.prod, raw=True).shift(1)
    pick = mom.idxmax(axis=1).fillna("USD")
    D["방어 모멘텀(IEF/금/달러 중 6개월 최고)"] = pd.Series([cand.at[d, p] for d, p in zip(cal, pick)], index=cal)
    D["지수 50% + 원화현금 50%"] = 0.5 * (ir if not is_usd else (1 + ir) * (1 + fr) - 1) + 0.5 * 0.025 / 252
    D["그냥 1배 보유(비교)"] = ir if not is_usd else (1 + ir) * (1 + fr) - 1
    for dname, d in D.items():
        r = pd.Series(np.where(above, risk_krw, d), index=cal) - above.astype(int).diff().abs().fillna(0) * 0.001
        if dname == "그냥 1배 보유(비교)":
            r = d
        for pn, lo, hi in BP.PERIODS[:3]:
            e = (1 + r.loc[lo:hi]).cumprod()
            mt = BP.metrics(e / e.iloc[0])
            rows.append({"위험자산": rname, "200일선 아래": dname, "구간": pn, "CAGR": mt["CAGR"], "MDD": mt["MDD"], "샤프": mt["샤프"]})
o = pd.DataFrame(rows)
o.to_csv("results/backtest/defensive.csv", index=False, encoding="utf-8-sig")
for rname in RISK:
    x = o[o["위험자산"] == rname].pivot_table(index="200일선 아래", columns="구간", values=["CAGR", "MDD", "샤프"], sort=False)
    print(f"\n=== {rname} (원화 기준)")
    print(x.round(2).to_string())
