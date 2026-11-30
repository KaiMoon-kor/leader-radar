"""변동성 대응 2가지 검증 (bt2 거래 재시뮬레이션).

대안2: 손절을 종목 변동성(ATR 20일)에 맞춤 → 1R 금액은 같게, 수량만 줄어듦.
  BASE      현재 (마지막 수축 저점 / 최대 -8%)
  ATRk      진입가 - k×ATR
  WIDEk     현재 손절과 k×ATR 중 더 넓은 쪽 (최대 -15%)
대안1: 지수 변동성 '추세'로 리스크 배수 조절 (신호일 당시 정보만)
  LVL       20일 변동성 > 직전 1년 중앙값 → 0.5배
  UP        20일 변동성 / 60일 변동성 > 1.2 (상승 추세) → 0.5배
  UPDN      UP 이면 0.5배, 20/60 < 0.8 (잦아드는 중)이면 1.0배, 그 사이 0.75배
  VIXTS     (US) VIX > VIX3M (단기 공포가 장기보다 큼) → 0.5배
  VIXUP     (US) VIX 5일평균 > 20일평균×1.1 → 0.5배
"""
import numpy as np
import pandas as pd
import yfinance as yf

from backtest import COST, indicators
from bt2 import exit_sim

T = pd.read_pickle("results/backtest/bt2_trades_KR_US.pkl")
base = (T["grade"] != "C") & (T["rs"] >= 80) & (T["dist"] >= -0.03)
SETS = {"US": T[base & (T.market == "US") & (T.rr_unc >= 3) & (T.regime == 1)],
        "KR": T[base & (T.market == "KR") & (T.rr_unc >= 3) & (T.last_contr <= 8)]}
PX = {"US": "data/bt/all_us.pkl", "KR": "data/bt/all_kr.pkl"}
IDX = {"US": "^GSPC", "KR": "^KS11"}
PER = (("05~14", "2005", "2014-12"), ("15~24", "2015", "2024-12"), ("25~", "2025", "2026-12"))
pd.set_option("display.width", 220)


def find(d, s):
    for k in (s, s + ".KS", s + ".KQ"):
        if k in d:
            return d[k]


def maxdd(r, order):
    eq = r.reindex(order.sort_values().index).cumsum()
    return float((eq.cummax() - eq).max())


out_stop, out_scale = [], []
for m, df in SETS.items():
    prices = pd.read_pickle(PX[m])
    recs = []
    for t in df.itertuples():
        raw = find(prices, t.sym)
        if raw is None:
            continue
        x = indicators(raw)
        a = {k: x[k].values for k in x.columns}
        idx = x.index
        if t.entry_date not in idx or t.sig_date not in idx:
            continue
        j, i = idx.get_loc(t.entry_date), idx.get_loc(t.sig_date)
        p, atr = t.entry_px, a["atrp"][i]
        stops = {"BASE": t.stop}
        for k in (1.5, 2, 2.5, 3):
            stops[f"ATR{k}"] = p * (1 - k * atr)
            stops[f"WIDE{k}"] = max(min(t.stop, p * (1 - k * atr)), p * 0.85)
        rec = {"sig_date": t.sig_date, "rr_unc": t.rr_unc}
        for name, s in stops.items():
            if s >= p:
                rec[name] = np.nan; continue
            xp, k2 = exit_sim(a, j, p, s, "E5")
            rec[name] = (xp / p - 1 - COST[m]) * p / (p - s)
            rec[name + "_exit"] = idx[k2]
            rec[name + "_rrok"] = t.rr_unc * (t.entry_px - t.stop) / (p - s) >= 3   # 넓힌 손절로도 손익비3 유지?
        recs.append(rec)
    r = pd.DataFrame(recs)
    names = [c for c in r.columns if c in ("BASE",) or (c[:3] in ("ATR", "WID") and "_" not in c)]
    for per, lo, hi in PER + (("전체", "2005", "2026-12"),):
        x = r[(r.sig_date >= lo) & (r.sig_date <= hi)]
        for nm in names:
            y = x.dropna(subset=[nm])
            ok = y[y[nm + "_rrok"]] if nm != "BASE" else y
            out_stop.append({"시장": m, "구간": per, "손절": nm, "n": len(y), "avgR": y[nm].mean(),
                             "합R": y[nm].sum(), "손절률": (y[nm] <= -0.8).mean(),
                             "최대낙폭R": maxdd(y[nm], y[nm + "_exit"]),
                             "손익비3유지n": len(ok), "유지avgR": ok[nm].mean()})

    # ---- 대안1: 지수 변동성 추세로 리스크 배수
    c = yf.download(IDX[m], start="2003-01-01", auto_adjust=True, progress=False)["Close"].squeeze().dropna()
    ret = c.pct_change()
    v20, v60 = ret.rolling(20).std(), ret.rolling(60).std()
    ratio = v20 / v60
    W = pd.DataFrame({"없음": 1.0,
                      "LVL": np.where(v20 > v20.rolling(252).median(), 0.5, 1.0),
                      "UP": np.where(ratio > 1.2, 0.5, 1.0),
                      "UPDN": np.where(ratio > 1.2, 0.5, np.where(ratio < 0.8, 1.0, 0.75))}, index=c.index)
    if m == "US":
        vx = yf.download(["^VIX", "^VIX3M"], start="2006-01-01", auto_adjust=True, progress=False)["Close"]
        W["VIXTS"] = (vx["^VIX"] > vx["^VIX3M"]).map({True: 0.5, False: 1.0}).reindex(c.index).ffill()
        v = vx["^VIX"]
        W["VIXUP"] = (v.rolling(5).mean() > v.rolling(20).mean() * 1.1).map({True: 0.5, False: 1.0}).reindex(c.index).ffill()
    r = r.dropna(subset=["BASE"])
    for k in W:
        r["w_" + k] = [W[k].asof(d) for d in r.sig_date]
    for per, lo, hi in PER + (("전체", "2005", "2026-12"),):
        x = r[(r.sig_date >= lo) & (r.sig_date <= hi)].dropna(subset=["w_" + k for k in W])
        for k in W:
            wr = x.BASE * x["w_" + k]
            out_scale.append({"시장": m, "구간": per, "배수": k, "n": len(x), "합R": wr.sum(),
                              "R/투입리스크": wr.sum() / x["w_" + k].sum(), "최대낙폭R": maxdd(wr, x.BASE_exit if "BASE_exit" in x else x.sig_date),
                              "합R/낙폭": wr.sum() / max(maxdd(wr, x["BASE_exit"]), 1e-9),
                              "축소비율": (x["w_" + k] < 1).mean()})

S, V = pd.DataFrame(out_stop), pd.DataFrame(out_scale)
S.to_csv("results/backtest/vol_stop.csv", index=False, encoding="utf-8-sig")
V.to_csv("results/backtest/vol_scale.csv", index=False, encoding="utf-8-sig")
print(S.round(2).to_string(index=False))
print()
print(V.round(2).to_string(index=False))
