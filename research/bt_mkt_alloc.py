"""미국·코스피·코스닥 세 시장 사이 비중 (각 시장은 변경 규칙대로 운용, 지수 부분만, 원화, 2005-06~).

비중 방식
  고정: 격자(10% 단위) 중 2005~14 샤프 최고 / 같은 비중(1/3씩)
  위험 균등: 직전 1년 변동성의 역수로 매월 재조정
  시장 간 모멘텀: 매월 직전 6개월 수익이 높은 시장에 더 (상위 1개 60%·나머지 20%씩)
  쉬는 돈 재배치: 기본 비중에서 대피 중인 시장의 대피분을 투자 중인 시장으로 옮김 (각 시장 노출 1.5배 이내)
판단: 2005~14(학습)에서 고른 방식이 2015~24, 2025~ 에서도 같은 비중보다 나은지.
"""
import contextlib
import io
import itertools

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt_final as F
    import bt_kosdaq as K

D = F.D
PER = [("2005~2014", "2005-06-01", "2014-12-31"), ("2015~2024", "2015-01-01", "2024-12-31"),
       ("2025~", "2025-01-01", "2100-01-01"), ("전체", "2005-06-01", "2100-01-01")]


def sleeve(m):
    cal, risk, shelter, above, vix, v3, rv = D.setup(m)
    fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    s = D.BP.index_tr(m).reindex(cal).ffill()
    ir = s.pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    r2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
    yr, mo = cal.year.values, cal.month.values
    th = F.D4.thrust_series(cal).shift(1).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
    use = dict(a=1, b=1, c=0, d=0, e=1, f=1) if m == "US" else dict(a=1, b=1, c=1, d=0, e=0, f=0, g=0)
    w, L = F.engine(above, vix.values, v3.values, th, yr, mo, {k: bool(v) for k, v in use.items()})
    if m == "KR":
        w = np.where((yr % 2 == 0) & (mo <= 9), w * 0.5, w)
    on = pd.Series(np.where(L >= 2, r2, risk), index=cal)            # 투자 부분 수익 (그날 배수)
    return pd.DataFrame({"w": w, "L": L, "on": on, "sh": shelter}, index=cal)


def kosdaq():
    cal = K.cal
    yr = cal.year.values
    w = (K.season & ~K.even_bad).astype(float)
    L = np.where((w > 0) & (yr % 2 == 1), 2.0, 1.0)
    on = pd.Series(np.where(L >= 2, K.lev2, K.ir), index=cal)
    return pd.DataFrame({"w": w, "L": L, "on": on, "sh": K.shelter}, index=cal)


S = {"US": sleeve("US"), "KS": sleeve("KR"), "KQ": kosdaq()}
# 거래일 합집합: 그 시장 휴장일은 수익 0 (비중·배수는 직전 값 유지). 교집합을 쓰면 한쪽 휴장일 수익이 사라진다.
cal = S["US"].index.union(S["KS"].index).union(S["KQ"].index)
cal = cal[cal >= "2005-06-01"]
S = {k: pd.DataFrame({"w": v["w"].reindex(cal).ffill().fillna(0), "L": v["L"].reindex(cal).ffill().fillna(1),
                      "on": v["on"].reindex(cal).fillna(0), "sh": v["sh"].reindex(cal).fillna(0)}) for k, v in S.items()}
R = pd.DataFrame({k: v["w"] * v["on"] + (1 - v["w"]) * v["sh"] for k, v in S.items()})   # 각 시장 단독 수익
SHV = S["US"]["sh"].values   # 대피 자산은 미국 상장(IEF·XL*), 미국 거래일에 움직임


def metrics(r):
    out = {}
    for pn, lo, hi in PER:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = D.BP.metrics(e / e.iloc[0])
        out[pn] = (m["CAGR"], m["MDD"], m["샤프"])
    return out


def fmt(o):
    return " | ".join(f"{o[p][0] * 100:5.1f}/{o[p][1] * 100:4.0f}/{o[p][2]:.2f}" for p in o)


def monthly_weights(fn):
    """월초에 fn(그때까지의 R) 으로 비중을 정해 한 달 유지."""
    W = pd.DataFrame(index=cal, columns=R.columns, dtype=float)
    first = ~cal.to_period("M").duplicated()
    cur = np.array([1 / 3] * 3)
    for i, d in enumerate(cal):
        if first[i] and i > 260:
            cur = fn(R.iloc[:i])
        W.iloc[i] = cur
    return W


def static(wts):
    return (R * np.array(wts)).sum(axis=1)


print("연수익%/최대낙폭%/샤프 : " + " | ".join(p for p, _, _ in PER))
for k in R:
    print(f"{'단독 ' + k:26s}", fmt(metrics(R[k])))
eq = static([1 / 3] * 3)
print(f"{'같은 비중 1/3씩':26s}", fmt(metrics(eq)))
# 격자 탐색: 학습 구간 샤프 최고
best, rows = None, []
for a, b in itertools.product(range(0, 11), repeat=2):
    c = 10 - a - b
    if c < 0:
        continue
    wts = [a / 10, b / 10, c / 10]
    o = metrics(static(wts))
    rows.append((wts, o))
    if best is None or o["2005~2014"][2] > best[1]["2005~2014"][2]:
        best = (wts, o)
print(f"{'학습구간 샤프 최고 ' + str(best[0]):26s}", fmt(best[1]))
bestall = max(rows, key=lambda x: x[1]["전체"][0])
print(f"{'(사후) 전체 수익 최고 ' + str(bestall[0]):26s}", fmt(bestall[1]), " <- 미래를 알고 고른 값, 참고만")
# 위험 균등
W = monthly_weights(lambda h: (lambda v: v / v.sum())(1 / h.iloc[-252:].std().values))
print(f"{'위험 균등(1년 변동성)':26s}", fmt(metrics((R * W).sum(axis=1))))
# 시장 간 모멘텀
def mom(h):
    r6 = (1 + h.iloc[-126:]).prod().values - 1
    w = np.full(3, 0.2)
    w[np.argmax(r6)] = 0.6
    return w
W = monthly_weights(mom)
print(f"{'모멘텀(6개월 1위 60%)':26s}", fmt(metrics((R * W).sum(axis=1))))
# 쉬는 돈 재배치
def pooled(base, cap=1.5):
    b = np.array(base)
    w = np.column_stack([S[k]["w"].values for k in R])
    on = np.column_stack([S[k]["on"].values for k in R])
    idle = (b * (1 - w)).sum(axis=1)                         # 대피 중인 몫
    full = (w >= 0.999)
    out = np.zeros(len(cal))
    for i in range(len(cal)):
        ex = b * w[i]                                         # 시장별 투자액
        room = np.where(full[i], b * (cap - 1), 0)            # 투자 중인 시장만 더 받음
        give = min(idle[i], room.sum())
        if room.sum() > 0:
            ex = ex + room / room.sum() * give
        out[i] = (ex * on[i]).sum() + (1 - ex.sum()) * SHV[i]
    return pd.Series(out, index=cal)
for base in ([1 / 3] * 3, best[0]):
    print(f"{'쉬는 돈 재배치 ' + str([round(x, 2) for x in base]):26s}", fmt(metrics(pooled(base))))
