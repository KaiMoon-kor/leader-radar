"""'장세를 미리 안다면' 가치 측정: 신호일 이후 지수 60거래일 수익률로 상승/횡보/하락 구분 → 거래 평균R.
비교용으로 신호일 당시 알 수 있는 상태(200일선 위/아래, 200일선 기울기)도 같이 본다."""
import numpy as np
import pandas as pd
import yfinance as yf

T = pd.read_pickle("results/backtest/bt2_trades_KR_US.pkl")
base = (T["grade"] != "C") & (T["rs"] >= 80) & (T["dist"] >= -0.03)
sets = {"US": (T[base & (T.market == "US") & (T.rr_unc >= 3)], "^GSPC"),
        "KR": (T[base & (T.market == "KR") & (T.rr_unc >= 3) & (T.last_contr <= 8)], "^KS11")}
pd.set_option("display.width", 200)
for m, (df, tk) in sets.items():
    c = yf.download(tk, start="2003-01-01", auto_adjust=True, progress=False)["Close"].squeeze().dropna()
    fwd = c.shift(-60) / c - 1
    ma = c.rolling(200).mean()
    df = df.copy()
    df["fwd"] = [fwd.asof(d) for d in df.sig_date]
    df["above"] = [(c / ma).asof(d) > 1 for d in df.sig_date]
    df["slope"] = [(ma / ma.shift(20)).asof(d) > 1 for d in df.sig_date]
    df = df.dropna(subset=["fwd"])
    df["미래장세"] = pd.cut(df.fwd, [-9, -0.05, 0.05, 9], labels=["하락(-5%↓)", "횡보", "상승(+5%↑)"])
    print(f"\n== {m} ({len(df)}건) 이후 60거래일 지수 기준 ==")
    print(df.groupby("미래장세", observed=True).R_E5.agg(n="size", avgR="mean", 승률=lambda r: (r > 0).mean()).round(2))
    print("당시 알 수 있는 것: 200일선 위 & 200일선 상승 / 그 외")
    k = df.above & df.slope
    print(df.groupby(k).R_E5.agg(n="size", avgR="mean").round(2))
    print("200일선 위&상승일 때 실제 미래 장세 비율:", df[k]["미래장세"].value_counts(normalize=True).round(2).to_dict())
