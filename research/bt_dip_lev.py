"""저점 재진입 때 레버리지를 섞으면? (원화, 2005~, bt_dip2/4 와 같은 틀)

지수 비중 w(자본 대비) 와 그 부분의 배수 L. 2배 = 지수 일간 ×2 - 연 1% 비용 (매일 리밸런싱 ETF 근사).
200일선 위(평상시) 배수: 1배 / 2배(사용자 설정 '200일선 위에서만 2배'와 같음) 두 경우 모두 본다.
재진입(200일선 아래) 변형
  R0 재진입 1배 (최종안)
  R1 재진입분 전부 2배 (1차 1/3×2, 2차 2/3×2)
  R2 1차 1배, 2차 때 2/3 를 2배로
  R3 재진입분 1배 + 2차 신호 뒤 60거래일만 2배
  R4 1차·2차 1배, 시장 폭 급반등(미국)·200일선 회복 뒤 60거래일 2배 (평상시 1배일 때만 의미)
"""
import numpy as np
import pandas as pd

import bt_dip2 as D
import bt_dip4 as D4


def build(above, t1, t2, t3, mode, up_lev):
    n = len(above)
    w, L = np.ones(n), np.full(n, float(up_lev))
    s1 = s2 = s3 = False
    since2 = since_back = 10 ** 9
    for i in range(n):
        if above[i]:
            if s1:                                   # 막 회복한 날: 재진입 상태 초기화, 회복 시점 기록
                since_back = 0
            s1 = s2 = s3 = False
            since2 = 10 ** 9
            w[i], L[i] = 1.0, up_lev
            if mode == "R4" and since_back < 60:
                L[i] = 2.0
            since_back += 1
            continue
        since_back = 10 ** 9
        s1 = s1 or bool(t1[i])
        if s1 and not s2 and t2[i]:
            s2, since2 = True, 0
        s3 = s3 or (s1 and bool(t3[i]))
        w[i] = 1.0 if s3 else 2 / 3 if s2 else 1 / 3 if s1 else 0.0
        if mode == "R1":
            L[i] = 2.0
        elif mode == "R2":
            L[i] = 2.0 if s2 else 1.0
        elif mode == "R3":
            L[i] = 2.0 if (s2 and since2 < 60) else 1.0
        else:
            L[i] = 1.0
        since2 += 1
    return w, L


def score(cal, risk1, risk2, shelter, w, L):
    w, L = pd.Series(w, index=cal), pd.Series(L, index=cal)
    rr = np.where(L >= 2, risk2, risk1)
    expo = w * L
    r = w * rr + (1 - w) * shelter - expo.diff().abs().fillna(0) * 0.001
    out = {}
    for pn, lo, hi in D.BP.PERIODS:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = D.BP.metrics(e / e.iloc[0])
        out[pn] = (m["CAGR"], m["MDD"], m["샤프"], m["최악 연도"])
    return out


for m in ("US", "KR"):
    cal, risk, shelter, above, vix, v3, rv = D.setup(m)
    # 1배·2배 일간 수익 (원화). risk 는 이미 원화 환산된 1배.
    s = (D.BP.index_tr("US") if m == "US" else D.BP.index_tr("KR")).reindex(cal).ffill()
    ir = s.pct_change().fillna(0)
    fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    risk2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
    t1 = (vix >= 30).values
    t2 = (vix < 0.95 * v3).values
    t3 = D4.thrust_series(cal).shift(1 if m == "US" else 2).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
    for up in (1, 2):
        print(f"\n===== {m}  평상시(200일선 위) {up}배   (연수익%/최대낙폭%/샤프/최악연도)")
        base_w = above.astype(float)
        print(f"{'대피만(재진입 없음)':28s}", {k: f"{v[0]*100:.1f}/{v[1]*100:.0f}/{v[2]}/{v[3]*100:.0f}" for k, v in
                                       score(cal, risk, risk2, shelter, base_w, np.full(len(cal), float(up))).items()})
        for mode, lab in (("R0", "R0 재진입 1배(최종안)"), ("R1", "R1 재진입 전부 2배"), ("R2", "R2 2차부터 2배"),
                          ("R3", "R3 2차 뒤 60일만 2배"), ("R4", "R4 회복 뒤 60일 2배")):
            if mode == "R4" and up == 2:
                continue
            w, L = build(above, t1, t2, t3, mode, up)
            o = score(cal, risk, risk2, shelter, w, L)
            print(f"{lab:28s}", {k: f"{v[0]*100:.1f}/{v[1]*100:.0f}/{v[2]}/{v[3]*100:.0f}" for k, v in o.items()})
