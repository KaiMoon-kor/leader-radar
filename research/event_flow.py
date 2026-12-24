"""실적 발표(미국)와 수급(한국)으로 이길 수 있나 (2026-12-24 사용자 요청). python research/event_flow.py US | KR

===== 결과 전에 고정 =====
[미국 실적] 발표 = SEC 8-K 2.02 접수 시각 (2004~). 장 마감(16시 뉴욕) 뒤면 다음 거래일이 반응일 d0.
 반응 = d0-1 종가 ~ d0+1 종가 수익 - 같은 기간 거래대금 통과 종목 평균. 등급은 직전 63거래일 발표들 중 백분위(미래 안 씀).
 매수 = d0+2 종가 (반응을 다 본 뒤 하루 더 기다림), 63거래일 보유, 편도 0.1%. 살아 있는 모든 이벤트 동일가중 (없는 날은 지수)
 U1 반응 상위 10%                      U2 상위 10% & 아직 주도주 아님 (발표 전 RS 40~80, 최근 126일 주도주 아님)  <- '미리 사기'
 U3 상위 10% & 이미 주도주              U4 이번·지난 발표 모두 상위 30% & 아직 주도주 아님
 U5 상위 10% & 반응일 거래대금이 평소(50일)의 3배 이상 & 아직 주도주 아님
 U6 (피하기) 하위 10% : 이후 정말 나쁜가
[한국 수급] 월말 판단, 다음 날 매수, 3개월 보유(매월 1/3), 상위 20종목, 편도 0.25%, 모두 위험 등급 1~3 안에서
 K1 외국인 지분 1개월 증가 상위          K2 3개월 증가 상위
 K3 조용한 매집: 3개월 지분 증가 상위 & 주가는 3개월 -10~+10% & 아직 주도주 아님   <- '미리 사기'
 K4 주도주 & 3개월 외국인 지분 증가 상위 절반   K5 주도주 & 감소 하위 절반 (K4 와 비교)
 K6 2022-11~ : 기관+외국인 20일 순매수/거래량 상위 10% (4년뿐이라 앞뒤 절반의 방향만 봄, 합격 대상 아님)
합격: 검증 2010~17, 시험 2018~26 모두
 1) 같은 종목군 평균(미국: 거래대금 통과 전체, 한국: 위험 1~3 전체)보다 높고 합친 월 t >= 2.9 (11개를 보므로 보정). 2~2.9 는 단서
 2) 지수보다 연수익과 샤프가 높음   3) 매수를 3일/8일(한국은 판단일 10일) 늦춰도 유지   4) 기여 상위 5종목을 빼도 지수보다 높음
"""
import pickle
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import pre_leader as PL
import reval as V
from beat_index import met

P = [("2005~09", "2005", "2009"), ("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026")]
tt = lambda d: d.mean() / (d.std() / np.sqrt(len(d)))
mo = lambda r: (1 + r.loc["2010":].fillna(0)).resample("ME").prod() - 1
f3 = lambda r: {pn: "{:.1f}%({:.0f}) {:.2f}".format(*[a * b for a, b in zip(met(r.loc[lo:hi].fillna(0)), (100, 100, 1))]) if met(r.loc[lo:hi].fillna(0)) else "-" for pn, lo, hi in P}


def judge(nm, r, uni, ix, alt=(), drop=None):
    c, i0, u0 = ([met(x.loc[lo:hi].fillna(0)) for _, lo, hi in P[1:]] for x in (r, ix, uni))
    t, ti = tt(mo(r) - mo(uni)), tt(mo(r) - mo(ix))
    a = all(x[0] > y[0] for x, y in zip(c, u0))
    b = all(x[0] > y[0] and x[2] > y[2] for x, y in zip(c, i0))
    al = [all(met(z.loc[lo:hi].fillna(0))[0] > y[0] for (_, lo, hi), y in zip(P[1:], i0)) for z in alt]
    d = drop is not None and all(met(drop.loc[lo:hi].fillna(0))[0] > y[0] for (_, lo, hi), y in zip(P[1:], i0))
    return {"방법": nm, **f3(r), "종목군 대비 t": round(t, 1), "지수 대비 t": round(ti, 1), "늦춰도(연%)": "/".join(f"{met(z.loc['2010':].fillna(0))[0] * 100:.0f}" for z in alt),
            "1종목군 2지수 3늦춤 4상위뺌": ("O" if a and t >= 2.9 else "△" if a and t >= 2 else "X") + ("O" if b else "X") + ("O" if al and all(al) else "X") + ("O" if d else "X")}


def us():
    pd.set_option("display.width", 230)
    D = pickle.load(open(bt3.OUT / "pre_leader_US.pkl", "rb"))
    E = pickle.load(open("data/bt/earn_dates.pkl", "rb"))
    px = B3.us_full()
    syms = [s for s in E if s in px and len(E[s])]
    C = pd.DataFrame({s: px[s]["Close"] for s in D["U"].columns}).astype("float32").loc["2003":]
    DV = pd.DataFrame({s: px[s]["Close"] * px[s]["Volume"] for s in syms}).astype("float32").loc["2003":]
    cal = C.index
    Z = C.ffill()
    U = D["U"].reindex(cal, method="ffill").fillna(False)
    lr = (Z / Z.shift(1) - 1).clip(-.5, 1)
    um = lr.where(U.shift(1).fillna(False).astype(bool)).mean(axis=1)
    rsm, lead, was = D["rs"], D["lead"], D["was"]
    me = D["me"]
    dv50 = DV.rolling(50, min_periods=30).mean()
    close_utc = (cal + pd.Timedelta(hours=16)).tz_localize("America/New_York").tz_convert("UTC")
    ev = []
    zc = Z.values
    ci = {s: i for i, s in enumerate(Z.columns)}
    cu = um.fillna(0).values
    for s in syms:
        k = np.unique(close_utc.searchsorted(E[s]))            # 접수 뒤 처음 마감하는 거래일 = 반응일
        j, prev = ci[s], -99
        col, dv, d50 = zc[:, j], DV[s].values, dv50[s].values
        uu, last = U[s].values, np.nan
        for d in k:
            if d - prev < 40 or d < 60 or d + 2 >= len(cal):     # 분기 1회만 (정정·예비 발표 중복 제거)
                continue
            if not uu[d - 1] or not np.isfinite(col[d - 1]) or col[d - 1] <= 0:
                continue
            prev = d
            m = me.searchsorted(cal[d - 1], side="right") - 1
            car = col[d + 1] / col[d - 1] - 1 - ((1 + cu[d]) * (1 + cu[d + 1]) - 1)
            ev.append((s, d, car, last, dv[d] / d50[d - 1] if d50[d - 1] > 0 else np.nan, rsm.iat[m, j] if m >= 0 else np.nan, bool(lead.iat[m, j]), bool(was.iat[m, j])))
            last = car
    ev = pd.DataFrame(ev, columns=["s", "d", "car", "prev", "vol", "rs", "lead", "was"]).sort_values(["d", "s"]).reset_index(drop=True)
    d, car = ev["d"].values, ev["car"].values
    lo = np.searchsorted(d, d - 63, side="left")
    hi = np.searchsorted(d, d, side="left")                     # 같은 날 발표는 비교에 안 씀
    ev["pct"] = [np.mean(car[a:b] < x) if b - a >= 100 else np.nan for a, b, x in zip(lo, hi, car)]
    g = ev.groupby("s")["pct"]
    ev["ppct"] = g.shift(1)
    pre = (~ev["lead"]) & (~ev["was"]) & ev["rs"].between(40, 80)
    M = {"U1 반응 상위 10%": ev["pct"] >= .9, "U2 상위 10% · 주도주 되기 전": (ev["pct"] >= .9) & pre, "U3 상위 10% · 이미 주도주": (ev["pct"] >= .9) & ev["lead"],
         "U4 두 번 연속 상위 30% · 되기 전": (ev["pct"] >= .7) & (ev["ppct"] >= .7) & pre, "U5 상위 10% · 거래 3배 · 되기 전": (ev["pct"] >= .9) & (ev["vol"] >= 3) & pre, "U6 (피하기) 하위 10%": ev["pct"] < .1}
    print("발표", len(ev), "해마다", ev.groupby(cal[ev["d"]].year).size().to_dict())
    ix = V.index_tr("US").reindex(cal).ffill().pct_change()
    # 이벤트 뒤 성과 (종목군 대비)
    lu = np.log1p(um.fillna(0)).cumsum().values
    lz = np.log(np.where(zc > 0, zc, np.nan))
    ev["f63"] = [np.exp(lz[min(a + 65, len(cal) - 1), ci[s]] - lz[a + 2, ci[s]]) - np.exp(lu[min(a + 65, len(cal) - 1)] - lu[a + 2]) if a + 65 < len(cal) else np.nan for s, a in zip(ev["s"], ev["d"])]
    ev["q"] = np.ceil(ev["pct"] * 5).clip(1, 5)
    yr = cal[ev["d"]].year
    print("반응 5등분 뒤 63일 초과수익 %:", {pn: {int(k): round(v, 1) for k, v in (ev[(yr >= int(a)) & (yr <= int(b))].groupby("q")["f63"].mean() * 100).items()} for pn, a, b in P})

    def port(q, wait=2, hold=63, skip=()):
        W = np.zeros((len(cal), 1))
        s_, n_ = np.zeros(len(cal)), np.zeros(len(cal))
        con = {}
        for s, a in zip(ev["s"][q], ev["d"][q]):
            if s in skip or a + wait + 1 >= len(cal):
                continue
            b, e = a + wait, min(a + wait + hold, len(cal) - 1)
            p = zc[b:e + 1, ci[s]]
            if not np.isfinite(p[0]):
                continue
            r = p[1:] / p[:-1] - 1
            r[0] -= 0.001
            r[-1] -= 0.001
            s_[b + 1:e + 1] += r
            n_[b + 1:e + 1] += 1
            if cal[a] >= pd.Timestamp("2010"):
                con[s] = con.get(s, 0) + p[-1] / p[0] - 1
        r = pd.Series(np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan), cal)
        return r.where(pd.Series(n_, cal) >= 5, ix), con, np.median(n_[cal >= "2010"])
    uni = um
    rows = [{"방법": "지수", **f3(ix)}, {"방법": "종목군 평균", **f3(uni)}]
    for n, q in M.items():
        r, con, k = port(q)
        top = sorted(con, key=con.get, reverse=True)[:5]
        rows.append({**judge(n, r, uni, ix, [port(q, 5)[0], port(q, 10)[0]], port(q, skip=top)[0]), "보유 종목": int(k)})
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    pickle.dump(ev, open(bt3.OUT / "earn_events.pkl", "wb"))
    will = D["will"]
    a = []
    for s, dd, z in zip(ev["s"][pre], ev["d"][pre], ev["pct"][pre]):
        m = me.searchsorted(cal[dd]) if cal[dd] <= me[-1] else None
        if m is not None and m < len(me) - 6 and np.isfinite(z):
            a.append((z, bool(will.iat[m, ci[s]]), cal[dd].year))
    a = pd.DataFrame(a, columns=["z", "w", "y"])
    print("되기 전 종목이 발표 뒤 6개월 안에 주도주가 된 비율 %:", {pn: {"반응 상위10%": round(a[(a.z >= .9) & a.y.between(int(x), int(y))].w.mean() * 100), "중간": round(a[a.z.between(.3, .7) & a.y.between(int(x), int(y))].w.mean() * 100), "하위10%": round(a[(a.z < .1) & a.y.between(int(x), int(y))].w.mean() * 100)} for pn, x, y in P})


def kr():
    pd.set_option("display.width", 230)
    res = {}
    for off in (0, 10):
        D = pickle.load(open(bt3.OUT / (f"pre_leader_KR_{off}.pkl" if off else "pre_leader_KR.pkl"), "rb"))
        U, F, rs = D["U"], D["F"], D["rs"]
        safe = U & (F["변동성"].where(U).rank(axis=1, pct=True) <= .6)
        has = F["외국인변화63"].notna()
        c1, c3 = F["외국인변화21"], F["외국인변화63"]
        pre = safe & (rs < 80) & ~D["was"]
        ld = safe & D["lead"]
        half = c3.where(ld).rank(axis=1, pct=True)
        S = {"K1 외국인 1개월 증가 상위": (c1, safe & has & (c1 > 0)), "K2 외국인 3개월 증가 상위": (c3, safe & has & (c3 > 0)), "K3 조용한 매집 · 되기 전": (c3, pre & (c3 > 0) & (F["r63"] >= -.1) & (F["r63"] <= .1)),
             "K4 주도주 · 외국인 증가 절반": (rs, ld & (half > .5)), "K5 주도주 · 외국인 감소 절반": (rs, ld & (half <= .5))}
        ix = V.index_tr("KR").reindex(D["close"].index).ffill().pct_change()
        uni = PL.port(D, safe.astype(float).where(safe), safe, 100000, 1, 0.0025)[0]
        res[off] = {n: PL.port(D, s, q, 20, 3, 0.0025) for n, (s, q) in S.items()}, uni, ix, D, S
    A, uni, ix, D, S = res[0]
    rows = [{"방법": "코스피", **f3(ix)}, {"방법": "위험 1~3 전체", **f3(uni)}, {"방법": "저위험 주도주 (지금 모델)", **f3(PL.port(D, D["rs"], S["K4 주도주 · 외국인 증가 절반"][1] | S["K5 주도주 · 외국인 감소 절반"][1], 20, 3, 0.0025)[0])}]
    for n, (r, con) in A.items():
        top = sorted(con, key=con.get, reverse=True)[:5]
        rows.append(judge(n, r, uni, ix, [res[10][0][n][0]], PL.port(D, *S[n], 20, 3, 0.0025, top)[0]))
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    e = mo(A["K4 주도주 · 외국인 증가 절반"][0]) - mo(A["K5 주도주 · 외국인 감소 절반"][0])
    print(f"K4-K5: 월 {e.mean() * 100:+.2f}%p t {tt(e):+.1f}")
    y = D["y"]
    for n in ("외국인변화21", "외국인변화63"):
        q = np.ceil(D["F"][n].where(S["K2 외국인 3개월 증가 상위"][1] | (D["U"] & (D["F"]["변동성"].where(D["U"]).rank(axis=1, pct=True) <= .6))).rank(axis=1, pct=True) * 5)
        print(f"{n} 5등분 뒤 3개월 평균 %:", {pn: {k: round(float(y.where(q == k).loc[a:b].mean(axis=1).mean()) * 100, 1) for k in range(1, 6)} for pn, a, b in P})
    # K6: 기관·외국인 일별 순매수 (2022-11~)
    K = pickle.load(open("data/bt/kr_investor.pkl", "rb"))
    px = B3.kr_full()
    net, vol, cl = {}, {}, {}
    for s, d in K.items():
        if s in px and len(d) > 100:
            net[s], cl[s] = d["inst"] + d["frgn"], d["close"]
            vol[s] = px[s]["Volume"].reindex(d.index)
    N, W, Cc = pd.DataFrame(net), pd.DataFrame(vol), pd.DataFrame(cl)
    sig = N.rolling(20, min_periods=15).sum() / W.rolling(20, min_periods=15).sum()
    dvv = (Cc * W).rolling(20, min_periods=15).mean()
    v = np.log(Cc / Cc.shift(1)).clip(-.4, .4).rolling(120, min_periods=80).std()
    ok = dvv >= 50e8
    f = Cc.shift(-64) / Cc.shift(-1) - 1
    rows = []
    for t in Cc.index[130:-65:5]:
        m = ok.loc[t] & v.loc[t].notna() & sig.loc[t].notna() & f.loc[t].notna()
        x = pd.DataFrame({"s": sig.loc[t][m], "v": v.loc[t][m].rank(pct=True), "f": f.loc[t][m]})
        x = x[x["v"] <= .6]
        if len(x) >= 40:
            k = x["s"].rank(pct=True)
            rows.append((t, x["f"][k > .9].mean() - x["f"].mean(), x["f"][k <= .1].mean() - x["f"].mean(), x["s"].rank().corr(x["f"].rank())))
    z = pd.DataFrame(rows, columns=["t", "상위10%", "하위10%", "순위상관"]).set_index("t")
    h = len(z) // 2
    print("K6 기관+외국인 20일 순매수 (위험 1~3), 다음 3개월 평균 대비 %p:", {n: {c: round(float(q[c].mean()) * (100 if c != "순위상관" else 1), 2) for c in z} for n, q in ((f"앞 {str(z.index[0])[:7]}~", z.iloc[:h]), (f"뒤 {str(z.index[h])[:7]}~", z.iloc[h:]))})


if __name__ == "__main__":
    for a in sys.argv[1:]:
        us() if a == "US" else kr()
