"""지수 배분 최종안 요소별 제거 시험 (ablation). 원화, 미국·코스피 2005~, 코스닥 2003~.

미국·코스피 전체안
  a) 200일선 아래 대피 (IEF 50% + 방어섹터 50%)
  b) VIX ≥ 30 -> 1/3 재진입
  c) VIX < 0.95×VIX3M -> 2/3
  d) 2차 뒤 60거래일 2배
  e) 미국 시장 폭 급반등 -> 전부 (미국만)
  f) 홀수해 200일선 위 2배
  g) 짝수해 1~9월 대피 (코스피만)
코스닥 전체안: 11~4월 보유 / 짝수해 1~9월 대피 / 홀수해 2배
요소 하나씩 빼고 세 구간 샤프·연수익·최대낙폭 비교. 판단: 빼서 세 구간 중 2곳 이상 나빠지면 유지.
"""
import contextlib
import io

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt_dip2 as D
    import bt_dip4 as D4
    import bt_kosdaq as K


def engine(above, vix, v3, thrust, yr, mo, use):
    n = len(above)
    w, L = np.ones(n), np.ones(n)
    s1 = s2 = s3 = False
    t2 = None
    for i in range(n):
        even19 = use.get("g") and yr[i] % 2 == 0 and mo[i] <= 9
        if above[i] or not use.get("a"):
            s1 = s2 = s3 = False
            t2 = None
            w[i] = 0.0 if even19 else 1.0
            L[i] = 2.0 if (use.get("f") and yr[i] % 2 == 1 and w[i] > 0) else 1.0
            continue
        if use.get("b"):
            s1 = s1 or vix[i] >= 30
        if use.get("c") and s1 and not s2 and v3[i] == v3[i] and vix[i] < 0.95 * v3[i]:
            s2, t2 = True, i
        if use.get("e") and s1 and thrust[i]:
            s3 = True
        w[i] = 1.0 if s3 else 2 / 3 if s2 else 1 / 3 if s1 else 0.0
        if even19:
            w[i] = 0.0
        L[i] = 2.0 if (use.get("d") and s2 and not s3 and i - t2 < 60) else 1.0
        if s3 and use.get("f") and yr[i] % 2 == 1:
            L[i] = 2.0
    return w, L


def metrics(cal, r, periods):
    out = {}
    for pn, lo, hi in periods:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = D.BP.metrics(e / e.iloc[0])
        out[pn] = (m["CAGR"], m["MDD"], m["샤프"])
    return out


def port(cal, r1, r2, sh, w, L):
    w, L = pd.Series(w, index=cal), pd.Series(L, index=cal)
    return w * np.where(L >= 2, r2, r1) + (1 - w) * sh - (w * L).diff().abs().fillna(0) * 0.001


def show(name, res, base):
    p3 = list(res)[:3]
    worse = sum(res[p][2] < base[p][2] - 0.005 for p in p3)
    cells = " | ".join(f"{res[p][0] * 100:5.1f}/{res[p][1] * 100:4.0f}/{res[p][2]:.2f}" for p in res)
    print(f"{name:30s} {cells}   (빼면 나빠진 구간 {worse}/3)" if base is not res else f"{name:30s} {cells}")


LAB = {"a": "200일선 대피", "b": "VIX30 1차", "c": "기간구조 2차", "d": "2차 뒤 60일 2배", "e": "시장 폭 급반등",
       "f": "홀수해 2배", "g": "짝수해 1~9월 대피"}
for m in ("US", "KR"):
    cal, risk, shelter, above, vix, v3, rv = D.setup(m)
    s = D.BP.index_tr(m).reindex(cal).ffill()
    ir = s.pct_change().fillna(0)
    fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    r2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
    th = D4.thrust_series(cal).shift(1).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
    yr, mo = cal.year.values, cal.month.values
    full = {k: True for k in "abcdef"} | ({"g": True} if m == "KR" else {}) | ({"e": False} if m == "KR" else {})
    keys = [k for k, v in full.items() if v]
    print(f"\n===== {'미국 S&P500' if m == 'US' else '코스피'}   연수익%/최대낙폭%/샤프 : " + " | ".join(p for p, _, _ in D.BP.PERIODS))
    base = metrics(cal, port(cal, risk, r2, shelter, *engine(above, vix.values, v3.values, th, yr, mo, full)), D.BP.PERIODS)
    show("전체안", base, base)
    for k in keys:
        u = dict(full)
        u[k] = False
        if k == "b":
            u["c"] = u["d"] = u["e"] = False         # 1차가 없으면 2·3차도 없음
        res = metrics(cal, port(cal, risk, r2, shelter, *engine(above, vix.values, v3.values, th, yr, mo, u)), D.BP.PERIODS)
        show(f"- {LAB[k]}" + (" (+2·3차)" if k == "b" else ""), res, base)
    hold = metrics(cal, risk, D.BP.PERIODS)
    show("(참고) 지수 1배 계속 보유", hold, base)

# 코스닥
cal = K.cal
yr, mo = cal.year.values, cal.month.values
season, even_bad, odd = K.season, K.even_bad, yr % 2 == 1


def kq(use):
    w = np.ones(len(cal), bool)
    if use["s"]:
        w &= season
    if use["e"]:
        w &= ~even_bad
    L = np.where(use["o"] & odd & w, 2.0, 1.0)
    ww = pd.Series(w.astype(float), index=cal)
    r = ww * np.where(L >= 2, K.lev2, K.ir) + (1 - ww) * K.shelter - (ww * L).diff().abs().fillna(0) * 0.001
    return metrics(cal, r, K.PER)


print("\n===== 코스닥   연수익%/최대낙폭%/샤프 : " + " | ".join(p for p, _, _ in K.PER))
full = {"s": True, "e": True, "o": True}
base = kq(full)
show("전체안", base, base)
for k, lab in (("s", "11~4월 계절"), ("e", "짝수해 1~9월 대피"), ("o", "홀수해 2배")):
    u = dict(full)
    u[k] = False
    show(f"- {lab}", kq(u), base)
