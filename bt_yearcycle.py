"""연 단위 계절성(홀수·짝수 해, 미국 대통령 4년 주기)을 각 지수 규칙에 겹쳤을 때 (원화).

미국·코스피 기본 = 단계형 R3 (200일선 아래 대피 + VIX 1/3 -> 2/3·60일 2배 -> 회복; 미국은 시장 폭 급반등 포함)
  + 짝수해 1~9월 대피 / + 중간선거해(2006,2010,...) 1~9월 대피 / + 홀수해 200일선 위에서 2배
코스닥 기본 = 11~4월 보유 + 짝수해 1~9월 대피 (bt_kosdaq G)
  변형: 짝수해 11~12월도 대피 (= 홀수해 11~12월 + 그다음 해 1~4월 중 홀수해만) / 홀수해 2배
"""
import contextlib
import io

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt_dip2 as D
    import bt_dip4 as D4
    import bt_dip_lev as LV
    import bt_kosdaq as K


def score(cal, r, periods):
    out = {}
    for pn, lo, hi in periods:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = D.BP.metrics(e / e.iloc[0])
        out[pn] = f"{m['CAGR'] * 100:.1f}/{m['MDD'] * 100:.0f}/{m['샤프']}"
    return out


def port(cal, risk1, risk2, shelter, w, L):
    w, L = pd.Series(w, index=cal), pd.Series(L, index=cal)
    rr = np.where(L >= 2, risk2, risk1)
    return w * rr + (1 - w) * shelter - (w * L).diff().abs().fillna(0) * 0.001


for m in ("US", "KR"):
    cal, risk, shelter, above, vix, v3, rv = D.setup(m)
    s = D.BP.index_tr(m).reindex(cal).ffill()
    ir = s.pct_change().fillna(0)
    fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    risk2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
    t3 = D4.thrust_series(cal).shift(1).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
    w, L = LV.build(above, (vix >= 30).values, (vix < 0.95 * v3).values, t3, "R3", 1)
    yr, mo = cal.year.values, cal.month.values
    even19 = (yr % 2 == 0) & (mo <= 9)
    mid19 = ((yr - 2) % 4 == 0) & (mo <= 9)
    odd_up = (yr % 2 == 1) & above.astype(bool)
    V = {"기본 R3": (w, L),
         "+ 짝수해 1~9월 대피": (np.where(even19, 0, w), L),
         "+ 중간선거해 1~9월 대피": (np.where(mid19, 0, w), L),
         "+ 홀수해 200일선 위 2배": (w, np.where(odd_up & (w == 1), 2, L)),
         "+ 짝수해 대피 + 홀수해 2배": (np.where(even19, 0, w), np.where(odd_up & (w == 1), 2, L))}
    print(f"\n===== {'미국 S&P500' if m == 'US' else '코스피'}  (연수익%/최대낙폭%/샤프, 원화)")
    for k, (ww, ll) in V.items():
        print(f"{k:28s}", score(cal, port(cal, risk, risk2, shelter, ww, ll), D.BP.PERIODS))

# 코스닥
yr, mo = K.cal.year.values, K.cal.month.values
season = K.season
G = season & ~K.even_bad
G2 = G & ~((yr % 2 == 0) & (mo >= 11))                    # 짝수해 11~12월도 대피
odd = yr % 2 == 1
print("\n===== 코스닥  (연수익%/최대낙폭%/샤프, 원화)")
for lab, w in (("G 11~4월 + 짝수해 1~9월 대피", G), ("G2 위 + 짝수해 11~12월도 대피", G2)):
    print(f"{lab + ' (1배)':34s}", K.score(w.astype(float)))
    print(f"{lab + ' (2배)':34s}", K.score(w.astype(float), up_lev=2))
for lab, w in (("G", G), ("G2", G2)):
    L = np.where(w & odd, 2.0, 1.0)
    ww = pd.Series(w.astype(float), index=K.cal)
    rr = np.where(L >= 2, K.lev2, K.ir)
    r = ww * rr + (1 - ww) * K.shelter - (ww * L).diff().abs().fillna(0) * 0.001
    print(f"{lab + ' 홀수해 2배 / 짝수해 1배':34s}", score(K.cal, r, K.PER))
