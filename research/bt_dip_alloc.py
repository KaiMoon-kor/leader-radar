"""지수 부분 계좌 단위 비교: 하락장 대피(현재 플레이북) vs 공포 구간 분할 재진입 (원화 기준, 1배, 2005~).

A 지수 계속 보유
B 현재 플레이북: 200일선 위 지수 / 아래 IEF 50% + 방어섹터(XLP·XLU·XLV) 50%
C B + VIX 분할 재진입: 200일선 아래로 내려간 뒤
     VIX ≥ 30 이 한 번이라도 나오면 지수 1/3, VIX 가 그 뒤 정점에서 20% 이상 내려오면 2/3, 200일선 회복 시 전부
D B + 공포 진정 한 번에: 200일선 아래에서 VIX 정점(≥30) 대비 -20% 가 되면 지수 전부
E B + VIX ≥ 40 이면 지수 전부 (극단 공포만)
판정은 전날 종가(코스피는 미국 VIX 를 이틀 전 값으로) -> 다음 날 수익에 적용. 비중 변경 비용 0.1%.
"""
import numpy as np
import pandas as pd
import yfinance as yf

import bt_portfolio as BP

pd.set_option("display.width", 220)
px = yf.download(["IEF", "XLP", "XLU", "XLV", "KRW=X", "^VIX"], start="2004-01-01", auto_adjust=True,
                 progress=False)["Close"].ffill()


def weights(above, vix):
    """200일선 아래 구간 안에서 공포 단계에 따른 지수 비중 (C, D, E)."""
    n = len(above)
    wC, wD, wE = np.ones(n), np.ones(n), np.ones(n)
    peak, hit30, eased = 0.0, False, False
    for i in range(n):
        if above[i]:
            peak, hit30, eased = 0.0, False, False
            continue
        v = vix[i]
        if np.isnan(v):
            wC[i] = wD[i] = wE[i] = 0
            continue
        peak = max(peak, v)
        hit30 = hit30 or v >= 30
        eased = eased or (peak >= 30 and v <= 0.8 * peak)
        wC[i] = (2 / 3 if eased else 1 / 3) if hit30 else 0
        wD[i] = 1.0 if eased else 0.0
        wE[i] = 1.0 if v >= 40 else 0.0
    return wC, wD, wE


rows = []
for name, s, usd, lag in (("미국 S&P500", BP.index_tr("US"), True, 1), ("코스피", BP.index_tr("KR"), False, 2)):
    cal = s.loc["2005-06-01":].index
    s = s.reindex(cal).ffill()
    fr = px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    k = lambda r: (1 + r) * (1 + fr) - 1
    a = {t: px[t].reindex(cal).ffill().pct_change().fillna(0) for t in ("IEF", "XLP", "XLU", "XLV")}
    shelter = k(0.5 * a["IEF"] + 0.5 * (a["XLP"] + a["XLU"] + a["XLV"]) / 3)
    ir = s.pct_change().fillna(0)
    risk = k(ir) if usd else ir
    above = (s > s.rolling(200, min_periods=150).mean()).shift(1).fillna(False).astype(bool).values
    vix = px["^VIX"].reindex(cal).ffill().shift(lag).values
    wC, wD, wE = weights(above, vix)
    W = {"A 지수 계속 보유": np.ones(len(cal)), "B 현재(아래면 대피)": above.astype(float),
         "C B + VIX 분할 재진입(1/3→2/3→전부)": wC, "D B + 공포 진정 시 전부": wD, "E B + VIX≥40 전부": wE}
    for lab, w in W.items():
        w = pd.Series(w, index=cal)
        r = w * risk + (1 - w) * shelter - w.diff().abs().fillna(0) * 0.001
        row = {"시장": name, "방법": lab, "평균 지수비중": round(w.mean(), 2)}
        for pn, lo, hi in BP.PERIODS:
            e = (1 + r.loc[lo:hi]).cumprod()
            m = BP.metrics(e / e.iloc[0])
            row[pn] = f"{m['CAGR'] * 100:.1f}% / {m['MDD'] * 100:.0f}% / {m['샤프']}"
        rows.append(row)
o = pd.DataFrame(rows)
o.to_csv("results/backtest/dip_alloc.csv", index=False, encoding="utf-8-sig")
print("연 수익률 / 최대 낙폭 / 샤프 (원화 기준)")
print(o.to_string(index=False))
