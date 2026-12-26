"""상승장에서만 내러티브 주도주 매매 (2026-12-26 사용자 요청: 적절한 표본이 나올 때까지 가다듬고 결론)
python research/narr_bull.py feat US|KR   -> 월말 동행 묶음 (병렬 가능)
python research/narr_bull.py dev          -> 1~3차 다듬기. 2015년까지의 신호만 씀
python research/narr_bull.py final        -> 고른 정의로 2016~26 을 한 번만 열고, 전체 규칙 계좌 판정

===== 결과를 보기 전에 고정 =====
상승장 = 그 시장 지수(S&P500 / 코스피 / 코스닥)가 신호일 종가로 200일선과 50일선 위.
내러티브 = 그때 알 수 있던 값만 (직전 월말). 나중에 붙인 이름표는 '미리 알았다면' 참고로만.
 N1 업종 초기 신호 (사이트의 '초기 신호'와 같은 정의)         N2 업종 주도 중, 거래대금 과열 아님
 N3 N1 또는 N2 = 지금 사이트가 좋게 보는 상태                  N4 이야기 확산: 검색량(한국 네이버 2016~)·공시 언급(미국 2001~)이 1년 중앙값의 1.25~2배
 N5 동행 묶음: 최근 120일 시장 대비 수익이 가장 비슷하게 움직인 종목 10개의 평균 상관 0.30 이상이고 그 절반 이상이 RS 80 이상 (이름 없는 테마. 모든 종목·전 기간)
 N6 N5 이면서 평균 상관이 6개월 전보다 0.05 이상 높음 (새로 묶이는 중)
표본
 지금 신호 = live_engine.pick 의 매수 신호 (미국은 참고용이지만 샀다면)
 넓은 신호 = 등급 C 만 뺀 모든 셋업. 지금 신호만으로는 표본이 모자라 내러티브 효과 자체를 재는 데 씀
비교 = 같은 시장, 같은 달, 상승장 신호 안에서 내러티브 있음 - 없음의 평균 R (청산은 지금 규칙). 달마다 차이를 내고 min(있음 건수, 없음 건수)의 제곱근으로 가중한 t.
 R 은 -2~10 으로 자름 (한두 건이 결론을 정하지 못하게. 자르지 않은 값도 표시). N1~N4 는 업종을 아는 종목끼리만 비교.
적절한 표본 = 진짜 차이가 0.3R 이면 80% 확률로 잡아내는 크기 (2.8 x 표준오차 <= 0.3R). 모자라면 '모름' 이라고 적고 넓은 신호로 간다.
다듬기 (2015 까지만): 1차 N1~N6. 2차 N5 의 이웃 수 5·10·20 x 상관 0.2·0.3·0.4 x 강한 이웃 30·50·70% (27가지), 업종 주도 기준 상위 10·20% x 과열 제외 여부 (4가지).
 3차 = 1·2차에서 세 시장 합친 t 가 가장 높고 표본이 적절하며 두 시장 이상 플러스인 것 하나를 고름. 그 이웃 값들도 같은 방향이어야 함. 없으면 t 가 가장 높은 것을 그대로 가져감.
최종 (2016~26 한 번): 합격 = 넓은 신호에서 세 시장 합친 t >= 2, 두 시장 이상 플러스, 표본 적절  그리고
 전체 규칙 계좌(세 칸 1/3, 1월 재조정, 칸별 규칙, 이자 포함)에서 '지금 운영' 보다 2016~20, 2021~26 모두 연수익·샤프 높고 월 t >= 2.
 계좌 방법: A 한국 지금 신호 중 상승장만 / B 그중 내러티브만 / C 넓은 신호 중 상승장+내러티브 (코스피 위험 1~3, 코스닥 보유 기간은 지킴) / D 지금 운영 + 미국 상승장+내러티브 지금 신호 / E = B + D
한계: 2016~26 자료는 다른 연구에서 이미 여러 번 봤으므로 완전히 새 자료는 아님. 미국은 현재 상장 종목만. 업종 분류는 현재 것.
"""
import contextlib
import io
import pickle
import sys

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt3
    import live_engine as LE
    import full_rules as FR
    import narrative_cases as NC
    import narrative_theme as NT
    import narrative_types as NY
    import reval as V
C = LE.C
MK = {"US": "US", "KS": "KR", "KQ": "KR"}
NM = {"US": "미국", "KS": "코스피", "KQ": "코스닥"}
KS_ = (5, 10, 20)
pd.set_option("display.width", 280)
pd.set_option("display.max_columns", 40)


def feat(m):
    """월말마다 종목별 가장 비슷한 이웃 k개의 평균 상관(t)과 RS 80 이상 비율(h)"""
    from bt2 import MIN_VAL
    px = LE.PX[m]
    fr = lambda c: pd.DataFrame({s: d[c] for s, d in px.items()}).astype("float32").loc["1993-06":]
    c = fr("Close")
    dv = (c * fr("Volume")).rolling(20, min_periods=15).mean()
    med = dv.median(axis=1).rolling(250, min_periods=20).mean()
    ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0) & c.notna()
    r = np.log(c / c.shift(1)).clip(-.35, .35)
    mom = sum(w * (c / c.shift(n) - 1) for w, n in ((.4, 63), (.2, 126), (.2, 189), (.2, 252)))
    rs = mom.where(ok).rank(axis=1, pct=True)
    res = r.sub(r.where(ok).mean(axis=1), axis=0).values
    me = c.index.to_series().groupby(c.index.to_period("M")).max()
    out = {}
    for p, d in me.items():
        i = c.index.get_loc(d)
        if i < 260:
            continue
        x = res[i - 119:i + 1]
        u = np.where(ok.values[i] & (np.isfinite(x).sum(0) >= 100))[0]
        if len(u) < 60:
            continue
        z = np.nan_to_num(x[:, u])
        z = (z - z.mean(0)) / (z.std(0) + 1e-9)
        q = (z.T @ z / len(z)).astype("float32")
        np.fill_diagonal(q, -1)
        q[q > .9] = -1                                       # 우선주·같은 회사의 다른 주식
        o = np.argpartition(-q, 20, axis=1)[:, :20]
        v = np.take_along_axis(q, o, 1)
        s = np.argsort(-v, axis=1)
        o, v = np.take_along_axis(o, s, 1), np.take_along_axis(v, s, 1)
        hot = (np.nan_to_num(rs.values[i][u]) >= .8)[o]
        out[p] = pd.DataFrame({**{f"t{k}": v[:, :k].mean(1) for k in KS_}, **{f"h{k}": hot[:, :k].mean(1) for k in KS_}}, index=c.columns[u])
    f = pd.concat(out).astype("float32")
    f.index.names = ["m", "sym"]
    f.to_pickle(bt3.OUT / f"narr_bull_{m}.pkl")
    print(m, f.shape, "달", len(out), "종목/달", int(len(f) / len(out)), "| N5 해당 비율", round(float(((f["t10"] >= .3) & (f["h10"] >= .5)).mean()), 3))


def industry(m):
    """업종 상태표 {이름: 월 x 업종 bool} (월말 값)"""
    p = NC.panel(m)
    ok = p["n"] >= 5
    cum = p["cum"].drop(columns="_", errors="ignore")
    r3, r6 = (cum - cum.shift(3)).where(ok), (cum - cum.shift(6)).where(ok)
    k3, k6 = r3.rank(axis=1, pct=True), r6.rank(axis=1, pct=True)
    a = p["above200"].where(ok)
    hot = p["share_ratio"] > 2
    lead = k6 >= .9
    p5 = (k3 >= .7) & ~lead & (((a - a.shift(3)) >= .25) | (p["nh"].where(ok) >= .2)) & ~hot
    return {"N1": p5, "N2": lead & ~hot, "N3": p5 | (lead & ~hot), "_ok": ok,
            **{f"업종 상위{int(round((1 - q) * 100))}%{' 과열 제외' if x else ''}": (k6 >= q) & (~hot if x else True) for q in (.9, .8) for x in (True, False)}}


def table(k, wide):
    """신호 표 + 상승장 여부 + 내러티브 값. wide=False 는 지금 신호"""
    m = MK[k]
    if wide:
        t = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
        t = t[t["kind"].isin(["P", "B"]) & ~t["gradeC"].astype(bool)]
        if m == "KR":
            t = t[t["sym"].map(LE.META).eq({"KS": "KOSPI", "KQ": "KOSDAQ"}[k])]
        t = t.assign(st=LE.stage(LE.CLOSE[k]).reindex(t["sig_date"], method="ffill").values)
        t = V.seq(t, "E5")
    else:
        t = LE.pick(k)
    t = t.assign(R0=t["ret_E5"] / t["stop_pct"], mo=t["sig_date"].dt.to_period("M")).reset_index(drop=True)
    t["R"] = t["R0"].clip(-2, 10)
    prev = t["mo"] - 1
    f = pd.read_pickle(bt3.OUT / f"narr_bull_{m}.pkl")
    a = f.reindex(pd.MultiIndex.from_arrays([prev, t["sym"]]))
    b = f.reindex(pd.MultiIndex.from_arrays([prev - 6, t["sym"]]))
    for c in f:
        t[c] = a[c].values
    t["dt10"] = a["t10"].values - b["t10"].values
    ind = t["sym"].map(NC.groups(m))
    t["ind"] = ind
    for n, z in industry(m).items():
        i, j = z.index.get_indexer(prev), z.columns.get_indexer(ind.fillna("-"))
        t[n] = np.where((i >= 0) & (j >= 0), z.values.astype(bool)[np.maximum(i, 0), np.maximum(j, 0)], False)
    with contextlib.redirect_stdout(io.StringIO()):
        att = NT.stages(m)[0]["관심"]
    th = t["sym"].map(NT.sector_map(m))
    v = pd.Series(np.nan, t.index)
    for x in att:
        s = th == x
        v[s] = att[x].reindex(t.loc[s, "sig_date"], method="ffill").values
    t["att"] = v
    t["ep"] = NY.label(t, m)["ep"].notna().values
    return t


def n5(k=10, c=.3, h=.5):
    return lambda t: pd.Series(np.where(t[f"t{k}"].notna(), (t[f"t{k}"] >= c) & (t[f"h{k}"] >= h), np.nan), t.index)


sec = lambda n: (lambda t: pd.Series(np.where(t["_ok"], t[n], np.nan).astype(float), t.index))
DEF1 = {"N1 업종 초기 신호": sec("N1"), "N2 업종 주도 중": sec("N2"), "N3 초기 신호 또는 주도": sec("N3"),
        "N4 이야기 확산(검색·공시)": lambda t: pd.Series(np.where(t["att"].notna(), t["att"] == 1, np.nan), t.index),
        "N5 동행 묶음": n5(), "N6 새로 묶이는 중": lambda t: pd.Series(np.where(t["dt10"].notna(), (n5()(t) == 1) & (t["dt10"] >= .05), np.nan), t.index)}
DEF2 = {**{f"묶음 이웃{k} 상관{c} 강함{int(h * 100)}%": n5(k, c, h) for k in KS_ for c in (.2, .3, .4) for h in (.3, .5, .7)},
        **{n: sec(n) for n in ("업종 상위10% 과열 제외", "업종 상위10%", "업종 상위20% 과열 제외", "업종 상위20%")}}


def diff(t, v, col="R"):
    """달마다 있음-없음 차이, 가중치"""
    x = t.assign(v=v)[v.notna()]
    g = x.groupby(["mo", "v"])[col].agg(["mean", "size"]).unstack()
    if ("mean", 1.0) not in g or ("mean", 0.0) not in g:
        return pd.DataFrame({"d": [], "w": []})
    g = g.dropna()
    return pd.DataFrame({"d": g["mean"][1.0] - g["mean"][0.0], "w": np.sqrt(np.minimum(g["size"][1.0], g["size"][0.0]))})


def wt(D):
    """가중 평균, 표준오차, t"""
    if len(D) < 6:
        return np.nan, np.nan, np.nan
    w = D["w"] / D["w"].sum()
    a = (w * D["d"]).sum()
    se = np.sqrt((w ** 2 * (D["d"] - a) ** 2).sum())
    return a, se, a / se


def score(T, fn, lo, hi, bull=True):
    row, al = {}, []
    n = 0
    for k, t in T.items():
        t = t[(t["sig_date"] >= lo) & (t["sig_date"] <= hi + "-12-31") & ((t["st"] == "상승장") == bull)]
        v = fn(t)
        D = diff(t, v)
        n1 = int((v == 1).sum())
        a, se, tt = wt(D)
        row[NM[k]] = f"{a:+.2f}R t{tt:.1f} ({n1}건)" if np.isfinite(a) else f"- ({n1}건)"
        row["_" + k] = a
        n += n1
        al.append(D)
    a, se, tt = wt(pd.concat(al))
    row.update({"합": f"{a:+.2f}R", "t": round(tt, 1), "건수": n, "잡을 수 있는 차이": round(2.8 * se, 2), "표본": "적절" if 2.8 * se <= .3 else "모자람"})
    return row


show = lambda d: d[[c for c in d if not c.startswith("_")]].to_string(index=False)


def tables(wide):
    f = bt3.OUT / f"narr_bull_t{int(wide)}.pkl"
    if not f.exists():
        pickle.dump({k: table(k, wide) for k in MK}, open(f, "wb"))
    return pickle.load(open(f, "rb"))


def dev():
    for wide in (False, True):
        T = tables(wide)
        print(f"\n===== 1차 · {'넓은 신호' if wide else '지금 신호'} · 1995~2015 · 상승장 안에서 내러티브 있음 - 없음 (같은 달)")
        print(show(pd.DataFrame([{"정의": n, **score(T, f, "1995", "2015")} for n, f in DEF1.items()] + [{"정의": "(참고) 미리 알았다면", **score(T, lambda t: t["ep"].astype(float), "1995", "2015")}])))
    d = pd.DataFrame([{"정의": n, **score(T, f, "1995", "2015")} for n, f in {**DEF1, **DEF2}.items()])
    print("\n===== 2차 · 넓은 신호 · 1995~2015")
    print(show(d.sort_values("t", ascending=False)))
    ok = d[(d["표본"] == "적절") & ((d[["_US", "_KS", "_KQ"]] > 0).sum(axis=1) >= 2)]
    b = (ok if len(ok) else d).sort_values("t", ascending=False).iloc[0]["정의"]
    print("\n===== 3차 · 고른 정의:", b)
    pickle.dump(b, open(bt3.OUT / "narr_bull_pick.pkl", "wb"))
    f = {**DEF1, **DEF2}[b]
    print(show(pd.DataFrame([{"구간": f"{a}~{z} {'상승장' if u else '상승장 아님'}", **score(T, f, a, z, u)} for a, z in (("1995", "2004"), ("2005", "2015"), ("1995", "2015")) for u in (True, False)])))


def acct(f):
    S = LE.index_rules()
    B = {k: FR.sleeve(S, k) for k in S}
    fx = {"US": S["US"]["fx"].values, "KS": None, "KQ": None}
    T, W = tables(False), tables(True)
    raw = {k: LE.signals(k) for k in MK}

    def go(k, t):
        t = V.seq(t.sort_values(["sym", "i"]), "E5")
        half = np.zeros(len(t), bool) if k == "US" else (LE.stage(LE.CLOSE["KS"]) == "하락장").reindex(t["sig_date"], method="ffill").values.astype(bool)
        t = t.assign(rk=np.where(half, C.KR_RISK_MULT_BELOW_200, 1.) * C.RISK_PCT[MK[k]])
        return LE.sim(k, t, B[k], fx[k])
    del raw
    live = {**B, **{k: LE.live(k, S)[0] for k in ("KS", "KQ")}}
    bull = lambda t: t[t["st"] == "상승장"]
    nar = lambda t: t[(f(t) == 1).values]
    if "grade" not in LE.FACT:
        LE.FACT["grade"] = LE.daily_grade()
    G = LE.FACT["grade"]

    def wide(k):
        t = W[k]
        if k == "KS":
            i, j = G.index.get_indexer(t["sig_date"]), G.columns.get_indexer(t["sym"])
            g = np.where((i >= 0) & (j >= 0), G.values[np.maximum(i, 0), np.maximum(j, 0)], np.nan)
            t = t[np.nan_to_num(g) <= 3]
        if k == "KQ":
            t = t[[LE.PB.kosdaq_hold(x) for x in t["entry_date"]]]
        return t
    n = {}

    def mk(nm, d):
        o = {}
        for k, t in d.items():
            r, c = go(k, t)
            o[k] = r
            n.setdefault(nm, {})[NM[k]] = c
        return o
    kr = ("KS", "KQ")
    A = {"지수만": B, "지금 운영": live,
         "A 한국 지금 신호, 상승장만": {**B, **mk("A", {k: bull(T[k]) for k in kr})},
         "B  〃 + 내러티브만": {**B, **mk("B", {k: nar(bull(T[k])) for k in kr})},
         "C 넓은 신호, 상승장+내러티브": {**B, **mk("C", {k: nar(bull(wide(k))) for k in kr})},
         "D 지금 운영 + 미국 상승장+내러티브": {**live, **mk("D", {"US": nar(bull(T["US"]))})}}
    A["E B + D"] = {**A["B  〃 + 내러티브만"], "US": A["D 지금 운영 + 미국 상승장+내러티브"]["US"]}
    A["(참고) 미리 알았다면, 한국 상승장"] = {**B, **mk("참고", {k: bull(T[k])[bull(T[k])["ep"].values] for k in kr})}
    P = [("2005~15", "2005", "2015"), ("2016~20", "2016", "2020"), ("2021~26", "2021", "2026"), ("전체", "2005", "2026")]
    R = {a: FR.account(x) for a, x in A.items()}
    rows = []
    for a, r in R.items():
        x = {"계좌": a, **FR.f3(r, P)}
        for b in ("지금 운영", "지수만"):
            u, v = [FR.met(r.loc[p:q]) for _, p, q in P[1:3]], [FR.met(R[b].loc[p:q]) for _, p, q in P[1:3]]
            mo = lambda z: (1 + z.loc["2016":]).resample("ME").prod() - 1
            d = mo(r) - mo(R[b])
            t = d.mean() / (d.std() / np.sqrt(len(d))) if d.std() > 0 else 0.
            w = all(g[0] > h[0] and g[2] > h[2] for g, h in zip(u, v))
            x[f"{b} 대비 t(16~)"], x[f"{b}보다"] = round(float(t), 1), "합격" if w and t >= 2 else "둘 다 위" if w else "-"
        rows.append(x)
    print(pd.DataFrame(rows).to_string(index=False))
    print("거래 수 (2005~):", n)


def final():
    b = pickle.load(open(bt3.OUT / "narr_bull_pick.pkl", "rb"))
    f = {**DEF1, **DEF2}[b]
    print("고른 정의:", b)
    for wide in (True, False):
        T = tables(wide)
        print(f"\n===== 최종 · {'넓은 신호' if wide else '지금 신호'}")
        print(show(pd.DataFrame([{"구간": f"{a}~{z} {'상승장' if u else '상승장 아님'}", **score(T, f, a, z, u)} for a, z in (("1995", "2015"), ("2016", "2026"), ("1995", "2026")) for u in (True, False)]
                                + [{"구간": "2016~2026 상승장, 미리 알았다면(참고)", **score(T, lambda t: t["ep"].astype(float), "2016", "2026")}])))
    print("\n===== 전체 규칙 계좌")
    acct(f)


if __name__ == "__main__":
    a = sys.argv[1:]
    feat(a[1]) if a[0] == "feat" else {"dev": dev, "final": final}[a[0]]()
