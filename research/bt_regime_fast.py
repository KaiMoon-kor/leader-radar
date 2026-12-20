"""빠른 장세 판별 신호 비교 (신호일 당시 알 수 있는 정보만 사용).

S200  지수 > 200일선 (현재 규칙)
M10   월말 지수 > 10개월 이동평균 (Faber 2007)
S50   지수 > 50일선
S50or200  50일선 또는 200일선 위 (빠른 재진입)
GC    50일선 > 200일선 (골든크로스, 느림)
VOL   지수 20일 변동성 < 직전 1년 중앙값 (Moreira-Muir 2017 아이디어)
BR50  전체 종목 중 50일선 위 비율 ≥ 50% (시장 폭)
EQ10  직전 청산된 신호 10건 평균R > 0 (전략 자체 성적)
"""
import numpy as np
import pandas as pd
import yfinance as yf

T = pd.read_pickle("results/backtest/bt2_trades_KR_US.pkl")
base = (T["grade"] != "C") & (T["rs"] >= 80) & (T["dist"] >= -0.03)
SETS = {"US": (T[base & (T.market == "US") & (T.rr_unc >= 3)], "^GSPC", "data/bt/all_us.pkl"),
        "KR": (T[base & (T.market == "KR") & (T.rr_unc >= 3) & (T.last_contr <= 8)], "^KS11", "data/bt/all_kr.pkl")}


def breadth(path):
    d = pd.read_pickle(path)
    up, cnt = None, None
    for df in d.values():
        if df is None or len(df) < 60 or "Close" not in df:
            continue
        c = df["Close"].astype(float)
        ok = c.rolling(50).count() == 50
        a = ((c > c.rolling(50).mean()) & ok).astype(float)
        up = a if up is None else up.add(a, fill_value=0)
        cnt = ok.astype(float) if cnt is None else cnt.add(ok.astype(float), fill_value=0)
    return (up / cnt).where(cnt >= 100)


rows = []
for m, (df, tk, path) in SETS.items():
    c = yf.download(tk, start="2003-01-01", auto_adjust=True, progress=False)["Close"].squeeze().dropna()
    ma50, ma200 = c.rolling(50).mean(), c.rolling(200).mean()
    me = c.resample("ME").last()
    m10 = (me > me.rolling(10).mean()).astype(float)
    m10.index = m10.index + pd.Timedelta(days=1)          # 월말 확정 후 다음날부터 사용
    vol = c.pct_change().rolling(20).std()
    sig = pd.DataFrame({
        "S200": (c > ma200), "S50": (c > ma50), "S50or200": (c > ma50) | (c > ma200),
        "GC": (ma50 > ma200), "VOL": vol < vol.rolling(252).median(),
    }).astype(float).loc["2004-06":]
    br = breadth(path)
    df = df.copy().sort_values("sig_date")
    for k in sig:
        df[k] = [sig[k].asof(d) for d in df.sig_date]
    df["M10"] = [m10.asof(d) for d in df.sig_date]
    df["BR50"] = [float(br.asof(d) >= 0.5) if not pd.isna(br.asof(d)) else np.nan for d in df.sig_date]
    closed = df[["exit_date", "R_E5"]].sort_values("exit_date")
    eq = []
    for d in df.sig_date:
        p = closed[closed.exit_date < d].tail(10)
        eq.append(float(p.R_E5.mean() > 0) if len(p) == 10 else np.nan)
    df["EQ10"] = eq
    cols = ["S200", "M10", "S50", "S50or200", "GC", "VOL", "BR50", "EQ10"]
    df = df.dropna(subset=cols)
    for per, lo, hi in (("05~14", "2005", "2014-12"), ("15~24", "2015", "2024-12"), ("25~", "2025", "2026-12"), ("전체", "2005", "2026-12")):
        x = df[(df.sig_date >= lo) & (df.sig_date <= hi)]
        rows.append({"시장": m, "구간": per, "필터": "없음", "n": len(x), "avgR": x.R_E5.mean(), "합R": x.R_E5.sum()})
        for k in cols:
            on, off = x[x[k] == 1], x[x[k] == 0]
            rows.append({"시장": m, "구간": per, "필터": k, "n": len(on), "avgR": on.R_E5.mean(), "합R": on.R_E5.sum(),
                         "막힌n": len(off), "막힌avgR": off.R_E5.mean()})

res = pd.DataFrame(rows)
res.to_csv("results/backtest/regime_fast.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 200)
print(res.round(2).to_string(index=False))
