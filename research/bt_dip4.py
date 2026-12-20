"""최종 후보 비교: 3단계 재진입의 2·3차 신호 조합 (원화, 지수 1배, 2005~, bt_dip2 와 같은 방식).

V0 현재: 200일선 아래 대피만
V1 VIX≥30 → 1/3, VIX 정점 -20% → 2/3, 200일선 회복 → 전부
V2 VIX≥30 → 1/3, 기간구조 정상화(VIX < 0.95×VIX3M) → 2/3, 200일선 회복 → 전부
V3 V2 + 미국 시장 폭 급반등(Zweig 방식) 이 나오면 → 전부 (200일선 회복 전이라도)
"""
import numpy as np
import pandas as pd

import bt2_data as B2
import bt_dip2 as D
from bt2 import MIN_VAL


def thrust_series(cal):
    st = B2.us_all()
    c = pd.DataFrame({s: d["Close"].astype("float64") for s, d in st.items()}).loc["2004-01-01":]
    v = pd.DataFrame({s: d["Volume"].astype("float64") for s, d in st.items()}).reindex(c.index)
    liq = (c * v).rolling(20).mean() >= MIN_VAL["US"]
    up, dn = (c.diff() > 0) & liq, (c.diff() < 0) & liq
    ema = (up.sum(axis=1) / (up.sum(axis=1) + dn.sum(axis=1)).clip(lower=1)).ewm(span=10, adjust=False).mean()
    t = (ema > 0.615) & (ema.rolling(10).min() < 0.40)
    return t.reindex(cal).fillna(False)


def weights3(above, t1, t2, t3):
    n = len(above)
    w = np.ones(n)
    s1 = s2 = s3 = False
    for i in range(n):
        if above[i]:
            s1 = s2 = s3 = False
            continue
        s1 = s1 or bool(t1[i])
        s2 = s2 or (s1 and bool(t2[i]))
        s3 = s3 or (s1 and bool(t3[i]))
        w[i] = 1.0 if s3 else 2 / 3 if s2 else 1 / 3 if s1 else 0.0
    return w


for m in ("US", "KR"):
    cal, risk, shelter, above, vix, v3, rv = D.setup(m)
    pk, peak = 0.0, np.zeros(len(cal))
    for i in range(len(cal)):
        pk = 0.0 if above[i] else max(pk, vix.iloc[i] if not np.isnan(vix.iloc[i]) else 0)
        peak[i] = pk
    t1 = (vix >= 30).values
    ease = (peak >= 30) & (vix.values <= 0.8 * peak)
    norm = (vix < 0.95 * v3).values
    th = thrust_series(cal).shift(1 if m == "US" else 2).fillna(False).values
    none = np.zeros(len(cal), bool)
    V = {"V0 현재(대피만)": above.astype(float),
         "V1 VIX30 → 정점-20% → 200일선": weights3(above, t1, ease, none),
         "V2 VIX30 → 기간구조 정상화 → 200일선": weights3(above, t1, norm, none),
         "V3 V2 + 시장 폭 급반등이면 전부": weights3(above, t1, norm, th)}
    print(f"\n===== {m}  (연수익%/최대낙폭%/샤프)")
    for k, w in V.items():
        print(f"{k:36s}", D.fmt(D.score(cal, risk, shelter, w)), "평균 지수비중", round(float(np.mean(w)), 2))
