"""연속(스펙트럼)형 저점 재진입 vs 단계형 (원화, 2005~, bt_dip2 틀).

200일선 아래(대피 중)에서 목표 지수 비중·배수를 연속 점수로 정한다.
  공포 F   = clip((그 하락 구간의 VIX 최고 - a) / (b - a), 0, 1)        기본 a=20, b=40
  진정 E   = clip((1.05 - VIX/VIX3M) / 0.15, 0, 1) × (F>0)              1.05 이상 0, 0.90 이하 1
  회복 P   = clip((종가/200일선 - 0.90) / 0.10, 0, 1)                   200일선 10% 아래 0 -> 200일선 1
  목표 비중 w = max(F × (1/3 + 1/3 × E), P × (F>0 ? 1 : 0.5))  (공포가 없었으면 200일선 근처라도 절반까지만)
  배수 L   = 1 + E × max(0, 1 - 진정 시작 후 경과일/60)               진정 직후 2배에서 60일에 걸쳐 1배로
리밸런싱: 목표와 현재의 실제 노출(비중×배수) 차이가 band 이상일 때만 맞춤. 비용 = 노출 변화 × 0.1%.
"""
import numpy as np
import pandas as pd

import bt_dip2 as D


def cont_target(above, vix, v3, ratio200, a=20, b=40, lev=True, usep=True):
    n = len(above)
    W, L = np.ones(n), np.ones(n)
    pk, t_e = 0.0, None
    for i in range(n):
        if above[i]:
            pk, t_e = 0.0, None
            continue
        v = vix[i]
        if np.isnan(v):
            W[i] = 0
            continue
        pk = max(pk, v)
        F = np.clip((pk - a) / (b - a), 0, 1)
        E = float(np.clip((1.05 - v / v3[i]) / 0.15, 0, 1)) * (F > 0) if not np.isnan(v3[i]) else 0.0
        P = float(np.clip((ratio200[i] - 0.90) / 0.10, 0, 1)) if usep else 0.0
        W[i] = max(F * (1 / 3 + E / 3), P * (1.0 if F > 0 else 0.5))
        if E > 0 and t_e is None:
            t_e = i
        if lev and t_e is not None:
            L[i] = 1 + E * max(0.0, 1 - (i - t_e) / 60)
    return W, L


def apply_band(W, L, band):
    n = len(W)
    w, l = W.copy(), L.copy()
    cw, cl, trades = W[0], L[0], 0
    for i in range(n):
        if abs(W[i] * L[i] - cw * cl) >= band or (W[i] == 1 and L[i] == 1 and (cw, cl) != (1.0, 1.0) and band > 0 and
                                                   abs(1 - cw * cl) >= 0.02):
            if (W[i], L[i]) != (cw, cl):
                trades += 1
            cw, cl = W[i], L[i]
        w[i], l[i] = cw, cl
    return w, l, trades


def score(cal, risk1, risk2, shelter, w, L):
    w, L = pd.Series(w, index=cal), pd.Series(L, index=cal)
    r = w * ((2 - L) * risk1 + (L - 1) * risk2) + (1 - w) * shelter - (w * L).diff().abs().fillna(0) * 0.001
    out = {}
    for pn, lo, hi in D.BP.PERIODS:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = D.BP.metrics(e / e.iloc[0])
        out[pn] = f"{m['CAGR'] * 100:.1f}/{m['MDD'] * 100:.0f}/{m['샤프']}"
    return out


def step_R3(above, vix, v3):
    import bt_dip_lev as LV
    t1 = (vix >= 30)
    t2 = (vix < 0.95 * v3)
    return LV.build(above, t1, t2, np.zeros(len(above), bool), "R3", 1)


for m in ("US", "KR"):
    cal, risk, shelter, above, vix, v3, rv = D.setup(m)
    s = (D.BP.index_tr(m)).reindex(cal).ffill()
    ir = s.pct_change().fillna(0)
    fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    risk2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
    ratio200 = (s / s.rolling(200, min_periods=150).mean()).shift(1).values
    vx, v3x = vix.values, v3.values
    print(f"\n===== {m}  (연수익%/최대낙폭%/샤프)")
    print(f"{'대피만':34s}", score(cal, risk, risk2, shelter, above.astype(float), np.ones(len(cal))))
    w, L = step_R3(above, vx, v3x)
    print(f"{'단계형 R3 (1/3→2/3·2배60일→전부)':34s}", score(cal, risk, risk2, shelter, w, L))
    for lv in (False, True):
        W, Lc = cont_target(above, vx, v3x, ratio200, lev=lv)
        for band in (0.0, 0.05, 0.10, 0.20):
            w2, l2, tr = apply_band(W, Lc, band)
            yrs = (cal[-1] - cal[0]).days / 365.25
            lab = f"연속형{' +레버리지' if lv else ''} 밴드 {int(band * 100)}% (연 {tr / yrs:.0f}회)"
            print(f"{lab:34s}", score(cal, risk, risk2, shelter, w2, l2))
    print("-- 민감도: 공포 구간 a~b (밴드 10%, 레버리지 포함)")
    for a, b in ((15, 35), (20, 35), (20, 40), (25, 45), (25, 50)):
        W, Lc = cont_target(above, vx, v3x, ratio200, a=a, b=b)
        w2, l2, tr = apply_band(W, Lc, 0.10)
        print(f"   VIX {a}~{b}:", score(cal, risk, risk2, shelter, w2, l2))
