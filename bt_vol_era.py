"""최근 급등락이 실제로 커졌는지: 연도별 지수 변동성·큰 변동일 비율·장중 폭, 주도주 거래의 손절폭·조기 손절 비율."""
import numpy as np
import pandas as pd
import yfinance as yf

pd.set_option("display.width", 200)
for tk in ("^GSPC", "^KS11"):
    d = yf.download(tk, start="2005-01-01", auto_adjust=True, progress=False)
    d.columns = d.columns.get_level_values(0)
    r = d.Close.pct_change()
    g = pd.DataFrame({"연변동성%": r.groupby(d.index.year).std() * np.sqrt(252) * 100,
                      "±2%일비율%": (r.abs() > 0.02).groupby(d.index.year).mean() * 100,
                      "장중폭%": ((d.High - d.Low) / d.Close).groupby(d.index.year).mean() * 100,
                      "갭%": ((d.Open / d.Close.shift() - 1).abs()).groupby(d.index.year).mean() * 100})
    print("\n==", tk)
    print(g.round(2).to_string())

T = pd.read_pickle("results/backtest/bt2_trades_KR_US.pkl")
base = (T["grade"] != "C") & (T["rs"] >= 80) & (T["dist"] >= -0.03) & (T.rr_unc >= 3)
x = T[base].copy()
x["yr"] = x.sig_date.dt.year
x["조기손절"] = (x.R_E5 <= -0.8) & (x.days_E5 <= 10)
x["이후회복"] = np.nan
g = x.groupby(["market", "yr"]).agg(n=("R_E5", "size"), 손절폭=("stop_pct", "median"),
                                    조기손절비율=("조기손절", "mean"), avgR=("R_E5", "mean"))
print("\n== 주도주 거래 (손절폭 중앙값 %, 10일 내 손절 비율)")
print(g.round(2).to_string())
