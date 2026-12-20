"""지수 보유 구간에서 VIX 활용법 비교 (지수만, 레버리지 0.5~2배, 전날 종가로 판정).

2배 ETF 일간 = 2×지수 - 연1% 비용. 레버리지 L: 1≤L≤2 는 1배+2배 혼합, L<1 은 남는 돈 현금(0%).
리밸런싱 비용: |L 변화| × 0.1%.
KR 은 VKOSPI 이력이 없어 미국 VIX(전날 값) 와 코스피 자체 실현변동성 두 가지로 시험.
"""
import numpy as np
import pandas as pd
import yfinance as yf

import bt_portfolio as BP

pd.set_option("display.width", 230)
vx = yf.download(["^VIX", "^VIX3M"], start="2003-01-01", auto_adjust=True, progress=False)["Close"]


def run(ir, L):
    L = pd.Series(L, index=ir.index).astype(float)
    two = 2 * ir - 0.01 / 252
    hi = L.clip(1, 2)
    r = np.where(L >= 1, (2 - hi) * ir + (hi - 1) * two, L * ir)
    r = r - L.diff().abs().fillna(0) * 0.001
    return pd.Series((1 + r).cumprod(), index=ir.index)


rows = []
for m in ("US", "KR"):
    idx = BP.index_tr(m)
    cal = idx.loc["2005-01-01":].index
    ir = idx.pct_change().reindex(cal).fillna(0)
    c = idx.reindex(cal)
    above = (c > c.rolling(200, min_periods=150).mean()).shift(1).fillna(False)
    # 미국: t-1 종가 때 VIX 확인 → t 수익률에 적용 (lag 1)
    # 한국: t-1 한국 장마감(15:30) 때는 같은 날짜 미국 VIX 가 아직 없음 → 그 전날 값 (lag 2) 로 미래 정보 차단
    lag = 1 if m == "US" else 2
    v = vx["^VIX"].reindex(cal).ffill().shift(lag)
    v3 = vx["^VIX3M"].reindex(cal).ffill().shift(lag)
    rv = (ir.rolling(20).std() * np.sqrt(252) * 100).shift(1)   # 자기 지수 실현변동성(%)
    vpeak = v.rolling(20).max()
    S = {
        "1배 보유": 1.0,
        "2배": 2.0,
        "2배 200일선 위에서만 (현재 기준)": np.where(above, 2, 1),
        "VIX 구간: <20 2배 / 20~30 1.5배 / >30 1배": np.select([v < 20, v < 30], [2, 1.5], 1),
        "VIX 구간 + 200일선": np.where(above, np.select([v < 20, v < 30], [2, 1.5], 1), 1),
        "VIX 공포구간(VIX>VIX3M)만 1배, 평소 2배": np.where(v > v3, 1, 2),
        "200일선 + 공포구간 1배": np.where(above & ~(v > v3), 2, 1),
        "변동성 목표(18/VIX, 1~2배)": (18 / v).clip(1, 2),
        "변동성 목표(18/VIX, 0.5~2배)": (18 / v).clip(0.5, 2),
        "변동성 목표 + 200일선": np.where(above, (18 / v).clip(1, 2), 1),
        "공포 정점 후 역발상: VIX>35 뒤 정점 -20% 하락 시 60일 2배": None,
        f"자기지수 실현변동성 목표(15/rv, 1~2배)": (15 / rv).clip(1, 2),
        "자기지수 실현변동성 목표 + 200일선": np.where(above, (15 / rv).clip(1, 2), 1),
    }
    # 역발상: VIX 가 35를 넘은 뒤 정점에서 20% 이상 내려오면 그날부터 60거래일 동안 2배, 그 외는 200일선 기준
    trig = (vpeak > 35) & (v < vpeak * 0.8)
    win = trig.astype(int).rolling(60, min_periods=1).max().astype(bool)
    S["공포 정점 후 역발상: VIX>35 뒤 정점 -20% 하락 시 60일 2배"] = np.where(win | above, 2, 1)
    for name, L in S.items():
        Ls = pd.Series(L, index=cal).fillna(1.0)
        eq = run(ir, Ls)
        for pname, a, b in BP.PERIODS:
            e = eq.loc[a:b]
            if len(e) < 50:
                continue
            rows.append({"시장": m, "방법": name, "구간": pname, "평균레버리지": round(Ls.loc[a:b].mean(), 2),
                         **BP.metrics(e / e.iloc[0])})

o = pd.DataFrame(rows)
o.to_csv("results/backtest/vix_core.csv", index=False, encoding="utf-8-sig")
for per in ("2005~2014", "2015~2024", "2025~", "전체 2005~"):
    print(f"\n===== {per}")
    print(o[o["구간"] == per].drop(columns="구간").to_string(index=False))
