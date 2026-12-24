"""지금까지의 개별주 시험에 '지수 200일선 아래면 대피' 를 씌워 다시 채점 (2026-12-24 사용자 질문). python research/gate_recheck.py

===== 결과 전에 고정 =====
앞선 시험들은 대부분 대피 없이 했다. 새 방법을 만들지 않고, 이미 시험한 방법의 일별 수익에 같은 관문을 씌운다.
관문이 닫히면 계좌 전체를 대피 자산으로, 열리면 그 방법의 그날 보유로 복귀. 비용: 전환마다 미국 0.15% 한국 0.3%, 지수는 0.1%.
관문·대피는 gate_trend.py 와 같음 (미국 = S&P500, 한국 = S&P500 전날 / 코스피 두 가지).
비교 = 같은 관문을 씌운 지수. 합격: 2010~17, 2018~26 모두 연수익·샤프 높음 + 합친 월 t >= 2.9 (2~2.9 단서).
대상: 미국 실적 6, 실적 눌림 8(비교용 6 포함), 시나리오 미국 15·한국 15, 한국 수급 5, 한국 저위험 주도주 1, 지금 매매 규칙 계좌 2
지금 매매 규칙: 신호 거래는 그대로 두고 쉬는 돈만 '지수' -> '관문 붙인 지수' 로 바꾼 계좌, 그리고 계좌 전체에 관문을 씌운 것.
덧붙여 gate_trend.py 계산이 맞는지: 관문 없는 'RS 상위 20 매월 교체' 를 다른 코드(beat_index.monthly)로 다시 계산해 비교.
"""
import contextlib
import io
import pickle

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import gate_trend as GT
import reval as V
from beat_index import met, monthly

PER = GT.PER
g2 = lambda x: [met(x.loc[a:b].fillna(0)) for _, a, b in PER]
mo = lambda x: (1 + x.loc["2010":].fillna(0)).resample("ME").prod() - 1


def gates(m, cal):
    g = bt3._index_close("US").dropna()
    gu = (g > g.rolling(200).mean()).astype(float)
    if m == "US":
        return {"S&P": gu.shift(1).reindex(cal).ffill().fillna(0) > 0}, GT.shelter_us(cal)
    k = bt3._index_close("KR").dropna()
    us = pd.Series(gu.values, gu.index + pd.Timedelta(days=1))
    return {"S&P": us.reindex(cal.union(us.index)).ffill().reindex(cal).fillna(0) > 0,
            "코스피": (k > k.rolling(200).mean()).astype(float).shift(1).reindex(cal).ffill().fillna(0) > 0}, pd.Series(0.025 / 252, cal)


def gated(r, q, sh, c):
    return r.where(q.shift(1).fillna(False).astype(bool), sh) - q.astype(int).diff().abs().fillna(0) * c


def table(m, S):
    ix0 = V.index_tr(m)
    rows, cache = [], {}
    for nm, r in S.items():
        r = r.loc["2009":]
        cal = r.index
        key = (len(cal), cal[0], cal[-1])
        if key not in cache:
            cache[key] = gates(m, cal)
        G, sh = cache[key]
        ix = ix0.reindex(cal).ffill().pct_change().fillna(0)
        r = r.where(r.notna(), ix)
        o = {"방법": nm, "대피 없이": " / ".join(f"{a[0] * 100:.1f}({a[1] * 100:.0f})" for a in g2(r))}
        for gn, q in G.items():
            a, b = gated(r, q, sh, .0015 if m == "US" else .003), gated(ix, q, sh, .001)
            c, i0 = g2(a), g2(b)
            t = GT.tt_(mo(a) - mo(b))
            w = all(x[0] > y[0] and x[2] > y[2] for x, y in zip(c, i0))
            o[f"대피 {gn}"] = " / ".join(f"{x[0] * 100:.1f}({x[1] * 100:.0f}) {x[2]:.2f}" for x in c)
            o[f"t {gn}"] = round(t, 1)
            o[f"판정 {gn}"] = "합격" if w and t >= 2.9 else "단서" if w and t >= 2 else "둘 다 위" if w else "-"
            if len(rows) == 0:
                print(m, gn, "관문 붙인 지수:", " / ".join(f"{x[0] * 100:.1f}({x[1] * 100:.0f}) {x[2]:.2f}" for x in i0), "| 그냥 지수:", " / ".join(f"{x[0] * 100:.1f}({x[1] * 100:.0f}) {x[2]:.2f}" for x in g2(ix)))
        rows.append(o)
    d = pd.DataFrame(rows)
    print(d.to_string(index=False))
    for gn in G:
        print(f"{m} {gn}: {len(d)}개 중", d[f"판정 {gn}"].value_counts().to_dict())


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 60)
    import earn_pullback as EP
    import event_flow as EF
    import pre_leader as PL
    import scenario_buy as SB
    S = {"US": {}, "KR": {}}
    old = EF.judge

    def rec(nm, r, *a, **k):
        S[rec.m][nm] = r
        return old(nm, r, *a, **k)
    EF.judge = rec
    with contextlib.redirect_stdout(io.StringIO()):
        rec.m = "US"
        EF.us()
        rec.m = "KR"
        EF.kr()
        EP.main("US")
    S["US"].update({f"실적 눌림 {k}": v for k, v in EP.REC.items()})
    for m in ("US", "KR"):
        S[m].update({f"시나리오 {k}·{n}": r for (k, n), r in SB.run(m, 0)[1].items()})
    mix = {}
    for off in (0, 5, 10, 15):
        D = pickle.load(open(bt3.OUT / (f"pre_leader_KR_{off}.pkl" if off else "pre_leader_KR.pkl"), "rb"))
        q = D["F"]["변동성"].where(D["U"]).rank(axis=1, pct=True)
        mix[off] = PL.port(D, D["rs"], D["U"] & D["lead"] & (q <= .6), 20, 3, .0025)[0].fillna(0)
    S["KR"]["저위험 주도주 (등급 1~3)"] = pd.DataFrame(mix).mean(axis=1)
    import audit_value as AV
    px = {}
    for m in ("US", "KR"):
        px[m] = B3.us_full() if m == "US" else B3.kr_full()
        T = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
        t = T[T["kind"].isin(["P", "B"])]
        for f in (["등급C제외", "손익비3+", "cz1.77+", "지수200일선위"] if m == "US" else ["등급C제외", "수축8이하"]):
            t = t[V.FILT[f](t)]
        t = V.seq(t, "E5")
        t = t.assign(exit_date=t["d_E5"], exit_px=t["x_E5"])
        ic, tr = bt3._index_close(m).dropna(), V.index_tr(m)
        S[m]["지금 매매 규칙 (쉬는 돈 지수)"] = AV.sim(m, t, px[m], ic, tr, True, .01, 8)[0].pct_change()
        G, sh = gates(m, tr.index)
        ix = tr.pct_change().fillna(0)
        for gn, q in G.items():
            z = gated(ix, q, sh, .001)
            r = AV.sim(m, t, px[m], ic, (1 + z).cumprod(), True, .01, 8)[0].pct_change()
            z = z.reindex(r.index)
            e = mo(r) - mo(z)
            print(f"지금 매매 규칙 {m}, 쉬는 돈만 대피({gn}):", " / ".join(f"{a[0] * 100:.1f}({a[1] * 100:.0f}) {a[2]:.2f}" for a in g2(r)), "vs 관문 지수", " / ".join(f"{a[0] * 100:.1f}({a[1] * 100:.0f}) {a[2]:.2f}" for a in g2(z)), f"t {GT.tt_(e):+.1f}")
    for m in ("US", "KR"):
        print()
        table(m, S[m])
    # 계산 확인: RS 상위 20 매월 교체, 관문 없음
    from bt2 import MIN_VAL
    for m, st in (("US", "1996"), ("KR", "2003")):
        C = pd.DataFrame({s: d["Close"] for s, d in px[m].items()}).astype("float64").loc[st:]
        W = pd.DataFrame({s: d["Volume"] for s, d in px[m].items()}).astype("float64").loc[st:]
        dv = (C * W).rolling(20, min_periods=15).mean()
        med = dv.median(axis=1).rolling(250, min_periods=20).mean()
        ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
        a, b, c = (C.rolling(n).mean() for n in (50, 150, 200))
        T = (C > a) & (a > b) & (b > c) & (c > c.shift(22)) & (C >= C.rolling(252).min() * 1.3) & (C >= C.rolling(252).max() * .75)
        rs = (.4 * (C / C.shift(63) - 1) + .2 * (C / C.shift(126) - 1) + .2 * (C / C.shift(189) - 1) + .2 * (C / C.shift(252) - 1)).where(ok)
        L = rs.where(T & (rs.rank(axis=1, pct=True) >= .8))
        r = monthly(C, lambda i: L.iloc[i].dropna().nlargest(20).index, .001 if m == "US" else .0025)
        print(f"계산 확인 {m} RS 상위 20 매월 (관문 없음, 다른 코드):", " / ".join(f"{x[0] * 100:.1f}({x[1] * 100:.0f})" for x in g2(r)))


if __name__ == "__main__":
    main()
