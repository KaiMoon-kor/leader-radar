"""종목이 속한 지수 기준 시장 필터 vs 현재(SPY / KOSPI) 비교.

US: S&P500(현재) / 나스닥종합 / 러셀2000 / 다우 / '자기 지수'(소형주→러셀, 나스닥 상장→나스닥, 그 외→S&P)
KR: 코스피(현재) / 코스닥 / '자기 지수'(코스닥 상장→코스닥)
거래 = bt2 v4 기준 거래(손익비3 캡 없음[US] / 캡[KR], 등급 C 제외, KR 마지막 수축 ≤8%), 청산 E5.
"""
import numpy as np
import pandas as pd
import yfinance as yf

T = pd.read_pickle("results/backtest/bt2_trades_KR_US.pkl")
IDX = {"GSPC": "^GSPC", "IXIC": "^IXIC", "RUT": "^RUT", "DJI": "^DJI", "KS11": "^KS11", "KQ11": "^KQ11"}
px = yf.download(list(IDX.values()), start="2003-01-01", auto_adjust=True, progress=False)["Close"]
above = {}
for k, t in IDX.items():
    c = px[t].dropna()
    above[k] = (c > c.rolling(200).mean()).where(c.rolling(200).count() == 200)


def state(k, d):
    s = above[k]
    v = s.asof(d)
    return np.nan if pd.isna(v) else float(v)


us_l = pd.read_pickle("data/cache/us_listing_20261128.pkl").set_index("Symbol")["Market"]
kr_l = pd.read_pickle("data/cache/kr_listing_20261128.pkl").set_index("Code")["Market"]

# 소형주 판별: 신호일 50일 평균 거래대금이 그날 신호 종목 전체에서 하위 절반 (시총 이력 없음 → 거래대금 대용)
us_px = pd.read_pickle("data/bt/all_us.pkl")


def dollar_vol(sym, d):
    df = us_px.get(sym)
    if df is None:
        return np.nan
    x = df.loc[:d].tail(50)
    return float((x["Close"] * x["Volume"]).mean()) if len(x) else np.nan


base = (T["grade"] != "C") & (T["rs"] >= 80) & (T["dist"] >= -0.03)
us = T[base & (T.market == "US") & (T.rr_unc >= 3)].copy()
kr = T[base & (T.market == "KR") & (T.rr_cap >= 3) & (T.last_contr <= 8)].copy()

us["exch"] = us.sym.map(us_l).fillna("NYSE")
us["dv"] = [dollar_vol(s, d) for s, d in zip(us.sym, us.sig_date)]
us["small"] = us["dv"] < us["dv"].quantile(0.5)
for k in ("GSPC", "IXIC", "RUT", "DJI"):
    us[k] = [state(k, d) for d in us.sig_date]
us["OWN"] = np.where(us.small, us.RUT, np.where(us.exch == "NASDAQ", us.IXIC, us.GSPC))
us["ALL4"] = us[["GSPC", "IXIC", "RUT", "DJI"]].min(axis=1)   # 4개 모두 200일선 위
us["ANY"] = us[["GSPC", "IXIC", "RUT", "DJI"]].max(axis=1)

kr["mkt"] = kr.sym.map(kr_l).fillna("KOSPI").str.replace(" GLOBAL", "")
for k in ("KS11", "KQ11"):
    kr[k] = [state(k, d) for d in kr.sig_date]
kr["OWN"] = np.where(kr.mkt == "KOSDAQ", kr.KQ11, kr.KS11)
kr["BOTH"] = kr[["KS11", "KQ11"]].min(axis=1)

rows = []
for mkt, df, cols in (("US", us, ["GSPC", "IXIC", "RUT", "DJI", "OWN", "ALL4", "ANY"]),
                      ("KR", kr, ["KS11", "KQ11", "OWN", "BOTH"])):
    df = df.dropna(subset=cols)
    for per, lo, hi in (("전체", "2005", "2026-12"), ("학습 05~14", "2005", "2014-12"), ("검증 15~24", "2015", "2024-12"), ("25~", "2025", "2026-12")):
        x = df[(df.sig_date >= lo) & (df.sig_date <= hi)]
        r0 = {"시장": mkt, "구간": per, "필터": "없음", "n": len(x), "avgR": x.R_E5.mean(), "합R": x.R_E5.sum()}
        rows.append(r0)
        for c in cols:
            on, off = x[x[c] == 1], x[x[c] == 0]
            rows.append({"시장": mkt, "구간": per, "필터": c, "n": len(on), "avgR": on.R_E5.mean(), "합R": on.R_E5.sum(),
                         "약세n": len(off), "약세avgR": off.R_E5.mean(), "차이": on.R_E5.mean() - off.R_E5.mean()})

res = pd.DataFrame(rows)
res.to_csv("results/backtest/regime_own.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(res.round(3).to_string(index=False))

# 지수끼리 200일선 상태 일치율 (일별)
d = pd.DataFrame(above).loc["2005":].dropna()
print("\nUS 일치율 (vs GSPC):", {k: round((d[k] == d.GSPC).mean(), 3) for k in ("IXIC", "RUT", "DJI")})
print("KR 일치율 KS11 vs KQ11:", round((d.KS11 == d.KQ11).mean(), 3))
print("\n소형주 비중", round(us.small.mean(), 2), "나스닥 상장 비중", round((us.exch == "NASDAQ").mean(), 2),
      "코스닥 비중", round((kr.mkt == "KOSDAQ").mean(), 2))
