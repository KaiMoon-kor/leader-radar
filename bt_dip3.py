"""공포 구간에 무엇을 살까: 주도주 vs 우량 주도주 vs 낙폭 과대주 vs 지수 (+ 시장 폭 급반등 신호).

공포 사건: VIX >= 30 첫날 (이후 60거래일 무시) / 공포 진정: 그 뒤 VIX 가 정점 대비 -20% 첫날.
그날 종가 기준으로 그룹을 만들고 다음 날 종가에 동일가중 매수 -> 60/120거래일 수익, 60일 안 최대 하락.
  주도주     : RS(12개월 가중) 상위 20%
  우량 주도주: 주도주 중 20일 평균 거래대금 상위 30% 이면서 20일 변동성 하위 절반 (대형·안정 대용)
  낙폭 과대주: RS 하위 20% (Daniel·Moskowitz 가 말한 반등 주도 그룹)
  전체       : 유동성 통과 전 종목
시장 폭 급반등(Zweig 방식): 상승 종목 비율 10일 지수이동평균이 0.40 아래에서 10거래일 안에 0.615 위로.
미국 2005~, 한국 2007~ (현재 상장 종목만이라 생존편향 있음: 낙폭 과대주 쪽에 유리).
"""
import numpy as np
import pandas as pd
import yfinance as yf

import bt2_data as B2
from bt2 import MIN_VAL

pd.set_option("display.width", 230)
vix = yf.download("^VIX", start="2003-01-01", auto_adjust=True, progress=False)["Close"].squeeze()


def panel(m):
    st = B2.us_all() if m == "US" else B2.kr_all()
    c = pd.DataFrame({s: d["Close"].astype("float64") for s, d in st.items()})
    v = pd.DataFrame({s: d["Volume"].astype("float64") for s, d in st.items()})
    c = c.loc["2004-01-01":]
    v = v.reindex(c.index)
    return c, v


def run(m):
    c, v = panel(m)
    dv = (c * v).rolling(20).mean()
    liq = dv >= MIN_VAL[m]
    raw = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
    rs = raw.where(liq).rank(axis=1, pct=True)
    vol20 = c.pct_change().rolling(20).std()
    idx = yf.download("SPY" if m == "US" else "069500.KS", start="2004-01-01", auto_adjust=True, progress=False)["Close"].squeeze()
    idx = idx.reindex(c.index).ffill()
    vx = vix.reindex(c.index).ffill().shift(0 if m == "US" else 1)
    # 공포 사건
    ev1, last = [], -999
    hi = (vx >= 30).values
    for i in np.where(hi)[0]:
        if i - last > 60 and i > 260:
            ev1.append(i)
        if hi[i]:
            last = i if i - last > 60 else last
    ev2 = []
    for i in ev1:
        pk = vx.iloc[i]
        for j in range(i, min(len(c) - 1, i + 120)):
            pk = max(pk, vx.iloc[j])
            if vx.iloc[j] <= 0.8 * pk:
                ev2.append(j)
                break
    cv, n = c.values, len(c)

    def basket(i, cols):
        j = i + 1
        if j + 120 >= n or len(cols) < 5:
            return None
        sub = cv[j:j + 121, [c.columns.get_loc(x) for x in cols]]
        ok = ~np.isnan(sub[0]) & ~np.isnan(sub[60])
        sub = sub[:, ok] / sub[0, ok]
        path = np.nanmean(sub, axis=1)
        return path[60] - 1, (path[120] - 1) if not np.isnan(path[120]) else np.nan, path[:61].min() - 1

    rows = []
    for lab, evs in (("VIX≥30 첫날", ev1), ("공포 진정(-20%)", ev2)):
        for i in evs:
            d = c.index[i]
            r = rs.iloc[i].dropna()
            lead = r[r >= 0.8].index
            dvi = dv.iloc[i][lead]
            big = dvi[dvi >= dvi.quantile(0.7)].index
            q = vol20.iloc[i][big]
            qual = q[q <= q.median()].index
            lose = r[r <= 0.2].index
            allc = r.index
            g = {"주도주": lead, "우량 주도주": qual, "낙폭 과대주": lose, "전체 동일가중": allc}
            row = {"사건": lab, "날짜": d.date(), "VIX": round(float(vx.iloc[i]), 1)}
            j = i + 1
            if j + 120 < n:
                row["지수_60"], row["지수_120"] = idx.iloc[j + 60] / idx.iloc[j] - 1, idx.iloc[j + 120] / idx.iloc[j] - 1
                row["지수_MAE"] = idx.iloc[j:j + 61].min() / idx.iloc[j] - 1
            for k, cols in g.items():
                b = basket(i, list(cols))
                if b:
                    row[f"{k}_60"], row[f"{k}_120"], row[f"{k}_MAE"] = b
            rows.append(row)
    o = pd.DataFrame(rows)
    print(f"\n============ {m}: 공포 구간 그룹별 수익 (동일가중, 사건별)")
    show = ["사건", "날짜", "VIX"] + [f"{k}_120" for k in ("지수", "주도주", "우량 주도주", "낙폭 과대주", "전체 동일가중")]
    print(o[show].round(3).to_string(index=False))
    for lab in o["사건"].unique():
        x = o[o["사건"] == lab]
        print(f"-- {lab} 평균 ({len(x)}건)")
        for k in ("지수", "주도주", "우량 주도주", "낙폭 과대주", "전체 동일가중"):
            if f"{k}_120" in x:
                print(f"   {k:8s} 60일 {x[f'{k}_60'].mean():+.3f}  120일 {x[f'{k}_120'].mean():+.3f}  "
                      f"60일 내 최대하락 {x[f'{k}_MAE'].mean():+.3f}  120일 지수 이긴 비율 {(x[f'{k}_120'] > x['지수_120']).mean():.0%}")
    # 시장 폭 급반등 (Zweig 방식)
    up = (c.diff() > 0) & liq
    dn = (c.diff() < 0) & liq
    ratio = up.sum(axis=1) / (up.sum(axis=1) + dn.sum(axis=1)).clip(lower=1)
    ema = ratio.ewm(span=10, adjust=False).mean()
    low_recent = ema.rolling(10).min() < 0.40
    thrust = (ema > 0.615) & low_recent
    evs, lastt = [], -999
    for i in np.where(thrust.values)[0]:
        if i - lastt > 60:
            evs.append(i)
        lastt = i
    print(f"-- 시장 폭 급반등 {len(evs)}건")
    rr = []
    for i in evs:
        j = i + 1
        if j + 120 < n:
            rr.append((c.index[i].date(), idx.iloc[j + 60] / idx.iloc[j] - 1, idx.iloc[j + 120] / idx.iloc[j] - 1))
    for x in rr:
        print("   ", x[0], f"60일 {x[1]:+.3f} 120일 {x[2]:+.3f}")
    base = idx.pct_change(120).shift(-121).dropna()
    if rr:
        print(f"   평균 120일 {np.mean([x[2] for x in rr]):+.3f} (아무 날 {base.mean():+.3f}), 상승 비율 {np.mean([x[2] > 0 for x in rr]):.0%}")
    o.to_csv(f"results/backtest/dip_groups_{m}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    for m in ("US", "KR"):
        run(m)
