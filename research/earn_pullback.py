"""실적 발표로 크게 오른 뒤 눌렸을 때 사기 (2026-12-24 사용자 제안). python research/earn_pullback.py US | KR

===== 결과 전에 고정 =====
대상: 발표 반응(전날~다음 날 종가, 평균 대비)이 직전 63일 발표 중 상위 10% 인 종목. 한국은 위험 등급 1~3 만.
 P0 = 발표 전날 종가, P1 = 발표 다음 날 종가. 발표 뒤 3~40거래일 안에 처음 조건이 되면 다음 날 종가에 매수. 63거래일 보유. 비용 편도 미국 0.1% 한국 0.25%
눌림 정의
 D1 절반 되돌림 : 종가가 오른 폭의 절반 아래로 내려왔지만 P0 보다는 위
 D2 고점 -8%    : 발표 뒤 최고 종가에서 8% 이상 내려왔지만 P0 보다는 위
 D3 50일선 근처 : 종가가 50일선의 +2% 이내로 내려왔고 P0 보다는 위 (발표 다음 날에는 50일선보다 5% 이상 위였던 종목만)
 D4 눌린 뒤 반등: D2 가 된 뒤 20일 안에 종가가 직전 5일 최고 종가를 넘은 날
각각 전체 / 아직 주도주 아닌 종목. 비교: 같은 이벤트를 바로(+2일) 산 경우, 안 눌리고 계속 간 종목, 무작위로 비슷한 날 산 같은 이벤트 종목(+3~40일)
합격 (검증 2010~17, 시험 2018~26. 한국은 2011~17): 1) 종목군 평균보다 두 기간 모두 높고 월 t >= 2.9 (2~2.9 단서) 2) 지수보다 연수익·샤프 모두 높음 3) 3일 늦게 사도 유지 4) 기여 상위 5종목 빼도 유지
시장마다 8가지, 모두 16가지를 봄.
"""
import pickle
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import reval as V
from beat_index import met

tt = lambda d: d.mean() / (d.std() / np.sqrt(len(d)))
REC = {}          # gate_recheck.py 가 일별 수익을 다시 씀


def main(m):
    pd.set_option("display.width", 230)
    D = pickle.load(open(bt3.OUT / f"pre_leader_{m}.pkl", "rb"))
    px = B3.us_full() if m == "US" else B3.kr_full()
    cols = D["U"].columns
    C = pd.DataFrame({s: px[s]["Close"] for s in cols}).astype("float32").loc["2003" if m == "US" else "2009":]
    cal, Z = C.index, C.ffill()
    U = D["U"].reindex(cal, method="ffill").fillna(False)
    R1 = (Z / Z.shift(1) - 1).clip(-.5 if m == "US" else -.4, 1 if m == "US" else .5)
    if m == "US":
        ev = pickle.load(open(bt3.OUT / "earn_events.pkl", "rb"))
        ev["p"] = ev["pct"]
        ev = ev[ev["p"] >= .9]
        grp, cost = U, 0.001
    else:
        ev = pickle.load(open(bt3.OUT / "kr_earn_events.pkl", "rb"))["R"]
        ev = ev[(ev["p_car"] >= .9) & (ev["vol"] <= .6)]
        vol = D["F"]["변동성"].where(D["U"]).rank(axis=1, pct=True)
        grp, cost = ((vol <= .6) & D["U"]).reindex(cal, method="ffill").fillna(False), 0.0025
    ev = ev.reset_index(drop=True)
    uni = R1.where(grp.shift(1).fillna(False).astype(bool)).mean(axis=1).fillna(0)
    ix = V.index_tr(m).reindex(cal).ffill().pct_change()
    PER = [("검증10~17" if m == "US" else "검증11~17", "2010" if m == "US" else "2011", "2017"), ("시험18~26", "2018", "2026")]
    zc, ma, ci = Z.values, Z.rolling(50).mean().values, {s: i for i, s in enumerate(cols)}
    n = len(cal)
    rng = np.random.default_rng(0)
    B = {k: [] for k in ("D1", "D2", "D3", "D4", "바로", "안 눌림", "무작위 날")}
    for i, (s, d) in enumerate(zip(ev["s"], ev["d"])):
        c, a50 = zc[:, ci[s]], ma[:, ci[s]]
        p0, p1 = c[d - 1], c[d + 1]
        if d + 45 >= n:
            continue
        w = c[d + 3:d + 41]
        hi = np.maximum.accumulate(c[d + 1:d + 41])[2:]
        above = w > p0
        first = lambda q: (int(np.flatnonzero(q)[0]) + d + 3) if q.any() else None
        x1 = first((w <= p0 + .5 * (p1 - p0)) & above)
        x2 = first((w <= hi * .92) & above)
        x3 = first((w <= a50[d + 3:d + 41] * 1.02) & above) if p1 > a50[d + 1] * 1.05 else None
        x4 = None
        if x2:
            for k in range(x2 + 1, min(x2 + 21, n - 2)):
                if c[k] > c[k - 5:k].max():
                    x4 = k if c[k] > p0 else None
                    break
        for k, x in (("D1", x1), ("D2", x2), ("D3", x3), ("D4", x4)):
            if x and x + 1 < n - 1:
                B[k].append((i, x + 1))
        B["바로"].append((i, d + 2))
        if x2 is None and (w > p0).all():
            B["안 눌림"].append((i, d + 41))
        B["무작위 날"].append((i, d + 4 + int(rng.integers(0, 38))))
    REC["_B"], REC["_ev"], REC["_cal"] = B, ev, cal          # kr_earn_full.py 가 진입일을 다시 씀
    np_ = (~ev["lead"]) & (~ev["was"]) & ev["rs"].between(40, 80)
    lu = np.log1p(uni).cumsum().values

    def port(L, late=0, skip=()):
        s_, k_, con = np.zeros(n), np.zeros(n), {}
        for i, b in L:
            s, b = ev["s"][i], b + late
            if s in skip or b + 1 >= n:
                continue
            e = min(b + 63, n - 1)
            p = zc[b:e + 1, ci[s]]
            r = np.clip(p[1:] / p[:-1] - 1, -.5, 1)
            r[0] -= cost
            r[-1] -= cost
            s_[b + 1:e + 1] += r
            k_[b + 1:e + 1] += 1
            con[s] = con.get(s, 0) + p[-1] / p[0] - 1
        r = pd.Series(np.where(k_ > 0, s_ / np.maximum(k_, 1), np.nan), cal)
        return r.where(pd.Series(k_, cal) >= 5, ix), con, k_
    lo = PER[0][1]
    g = lambda x: [met(x.loc[a:b].fillna(0)) for _, a, b in PER]
    mo = lambda x: (1 + x.loc[lo:].fillna(0)).resample("ME").prod() - 1
    f = lambda x: {pn: f"{z[0] * 100:.1f}%({z[1] * 100:.0f}) {z[2]:.2f}" for (pn, _, _), z in zip(PER, g(x))}
    i0, u0 = g(ix), g(uni)
    rows = [{"방법": "지수", **f(ix)}, {"방법": "종목군 평균" if m == "US" else "위험 1~3 전체", **f(uni)}]
    NM = {"D1": "D1 절반 되돌림", "D2": "D2 고점 -8%", "D3": "D3 50일선 근처", "D4": "D4 눌린 뒤 반등", "바로": "(비교) 바로 +2일", "안 눌림": "(비교) 안 눌린 종목 +41일", "무작위 날": "(비교) 무작위 날"}
    for k in B:
        for sub, q in (("전체", None), ("되기 전", np_)):
            L = [x for x in B[k] if q is None or q[x[0]]]
            r, con, cnt = port(L)
            REC[f"{NM[k]} · {sub}"] = r
            ex = np.array([zc[min(b + 63, n - 1), ci[ev["s"][i]]] / zc[b, ci[ev["s"][i]]] - np.exp(lu[min(b + 63, n - 1)] - lu[b]) for i, b in L if b + 63 < n and cal[b] >= pd.Timestamp(lo)])
            c = g(r)
            t, ti = tt(mo(r) - mo(uni)), tt(mo(r) - mo(ix))
            top = sorted(con, key=con.get, reverse=True)[:5]
            ok = lambda x: all(a[0] > b[0] for a, b in zip(g(x), i0))
            a = all(x[0] > y[0] for x, y in zip(c, u0))
            rows.append({"방법": f"{NM[k]} · {sub}", **f(r), "평균 대비 t": round(t, 1), "지수 대비 t": round(ti, 1), "건수": len(L), "거래당 초과": f"{ex.mean() * 100:+.1f}%", "보유": int(np.median(cnt[cal >= lo])),
                         "1평균 2지수 3늦춤 4상위뺌": ("O" if a and t >= 2.9 else "△" if a and t >= 2 else "X") + ("O" if all(x[0] > y[0] and x[2] > y[2] for x, y in zip(c, i0)) else "X") + ("O" if ok(port(L, 3)[0]) else "X") + ("O" if ok(port(L, 0, top)[0]) else "X")})
    print(f"\n===== {m}: 발표 반응 상위 10% {len(ev)}건")
    print(pd.DataFrame(rows).fillna("").to_string(index=False))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
