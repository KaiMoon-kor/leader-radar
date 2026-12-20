"""코스닥 지수 보유 규칙: 계절성(11~4월 보유 / 5~10월 대피) × 200일선 × 짝수해 × VIX 재진입 × 2배 (원화, 2003~).

코스닥 = ^KQ11 가격지수(배당 거의 없음). 2배 = 일간 ×2 - 연 1% (KODEX 코스닥150레버리지 근사).
대피 = 미국 IEF 50% + 방어섹터 50% (원화 환산) — 코스피 규칙과 같은 자산.
판정은 전날 종가, 월 경계는 그 달 첫 거래일부터 적용. 비중 변경 비용 0.1%.
구간: 2003~2010 / 2011~2018 / 2019~
"""
import numpy as np
import pandas as pd
import yfinance as yf

import bt_portfolio as BP

PER = [("2003~2010", "2003-07-01", "2010-12-31"), ("2011~2018", "2011-01-01", "2018-12-31"),
       ("2019~", "2019-01-01", "2100-01-01"), ("전체 2003~", "2003-07-01", "2100-01-01")]
px = yf.download(["^KQ11", "IEF", "XLP", "XLU", "XLV", "KRW=X", "^VIX", "^VIX3M"], start="2002-01-01",
                 auto_adjust=True, progress=False)["Close"]
kq = px["^KQ11"].dropna()
cal = kq.loc["2003-07-01":].index
P = px.reindex(cal).ffill()
fr = P["KRW=X"].pct_change().fillna(0)
k = lambda r: (1 + r) * (1 + fr) - 1
a = {t: P[t].pct_change().fillna(0) for t in ("IEF", "XLP", "XLU", "XLV")}
shelter = k(0.5 * a["IEF"] + 0.5 * (a["XLP"] + a["XLU"] + a["XLV"]) / 3)
ir = kq.reindex(cal).pct_change().fillna(0)
lev2 = 2 * ir - 0.01 / 252
c = kq.reindex(cal)
above = (c > c.rolling(200, min_periods=150).mean()).shift(1).fillna(False).values
mo, yr = cal.month.values, cal.year.values
season = np.isin(mo, [11, 12, 1, 2, 3, 4])                  # 11~4월 보유
even_bad = (yr % 2 == 0) & (mo <= 9)
vix = P["^VIX"].shift(1).values
v3 = P["^VIX3M"].shift(1).values


def reentry(base_on):
    """base_on 이 False 인 구간에서 VIX 단계형 재진입 (1차 1/3, 2차 2/3·60일 2배). base_on 이 True 면 그대로 1."""
    n = len(cal)
    w, L = np.zeros(n), np.ones(n)
    s1 = s2 = False
    t2 = None
    for i in range(n):
        if base_on[i]:
            w[i], s1, s2, t2 = 1.0, False, False, None
            continue
        if not above[i]:                                     # 재진입은 200일선 아래(하락장)에서만
            s1 = s1 or vix[i] >= 30
            if s1 and not s2 and v3[i] == v3[i] and vix[i] < 0.95 * v3[i]:
                s2, t2 = True, i
        w[i] = 2 / 3 if s2 else 1 / 3 if s1 else 0.0
        if s2 and i - t2 < 60:
            L[i] = 2.0
    return w, L


def score(w, L=None, up_lev=1.0):
    w = pd.Series(np.asarray(w, float), index=cal)
    L = pd.Series(np.full(len(cal), up_lev) if L is None else np.where(np.asarray(w) > 0, np.maximum(L, 1), 1) * 1.0,
                  index=cal)
    if up_lev == 2:
        L = pd.Series(np.where(w > 0, 2.0, 1.0), index=cal)
    rr = np.where(L >= 2, lev2, ir)
    r = w * rr + (1 - w) * shelter - (w * L).diff().abs().fillna(0) * 0.001
    out = {}
    for pn, lo, hi in PER:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = BP.metrics(e / e.iloc[0])
        out[pn] = f"{m['CAGR'] * 100:.1f}/{m['MDD'] * 100:.0f}/{m['샤프']}"
    return out


S = {
    "A 코스닥 계속 보유": np.ones(len(cal)),
    "B 200일선 위에서만": above.astype(float),
    "C 계절(11~4월)만": season.astype(float),
    "D 계절 + 200일선 위": (season & above).astype(float),
    "E 200일선 + 짝수해 1~9월 대피": (above & ~even_bad).astype(float),
    "F 계절 + 200일선 + 짝수해 대피": (season & above & ~even_bad).astype(float),
    "G 계절 + 짝수해 대피 (200일선 무시)": (season & ~even_bad).astype(float),
}
print("연수익% / 최대낙폭% / 샤프 (원화)")
for kname, w in S.items():
    print(f"{kname:30s}", score(w))
w, L = reentry(season & above)
print(f"{'H D + 하락장 VIX 재진입(계절 무관)':30s}", score(w, L))
sea_re = season & above
w2, L2 = reentry(sea_re)
w2 = np.where(season | (w2 > 0) & season, w2, np.where(~season, 0, w2))   # 재진입도 계절(11~4월) 안에서만
print(f"{'I D + 재진입(11~4월 안에서만)':30s}", score(w2, L2))
print("-- 2배(KODEX 코스닥150레버리지 근사)로 보유할 때")
for kname in ("A 코스닥 계속 보유", "D 계절 + 200일선 위", "F 계절 + 200일선 + 짝수해 대피"):
    print(f"{kname + ' (2배)':30s}", score(S[kname], up_lev=2))
# 계절 경계 민감도
print("-- 보유 달 바꿔보기 (+200일선)")
for lab, mos in (("10~4월", [10, 11, 12, 1, 2, 3, 4]), ("11~4월", [11, 12, 1, 2, 3, 4]), ("11~3월", [11, 12, 1, 2, 3]),
                 ("12~4월", [12, 1, 2, 3, 4]), ("11~5월", [11, 12, 1, 2, 3, 4, 5])):
    print(f"   {lab:8s}", score((np.isin(mo, mos) & above).astype(float)))
