"""한국 실적 발표를 실제 규칙 전체 계좌로 시험 (2026-12-24 사용자 지시). 먼저 kr_earn.py, earn_pullback.py KR 을 돌린 뒤 python research/kr_earn_full.py

===== 결과 전에 고정 =====
계좌 = full_rules.py 의 지금 운영(v6.4): 미국·코스피·코스닥 1/3, 1월 재조정, 칸마다 다른 지수 규칙, 미국 개별주 없음, 한국 개별주 v6.4.
[가] 실적 종목을 개별주로 산다: 한국 개별주 신호를 v6.4 대신 실적 신호로 바꾼 계좌.
  매매 방식은 지금 개별주와 같음: 신호 다음다음 거래일(반응을 다 본 뒤) 시가 매수, 손절 -8%, 거래량 실린 50일선 이탈 매도, 1회 1%(코스피 200일선 아래 0.5%), 25%·8종목.
  코스피는 위험 1~3등급만, 코스닥은 코스닥 지수 보유 기간에만. 코스피 종목은 코스피 칸, 코스닥 종목은 코스닥 칸 돈으로.
  R1 반응 상위 10% / R2 그중 주도주 되기 전 / R3 그중 이미 주도주 / G1 이익 증가 상위 10% / G2 그중 되기 전 / G3 흑자 전환 / G4 이익·반응 상위 30%·되기 전 / D1~D4 급등 뒤 눌림 (정의는 kr_earn.py, earn_pullback.py)
[나] 지금 v6.4 매수 신호를 최근 실적으로 거른다 (최근 120일 안 발표가 없으면 그대로 둠)
  F1 이익 증가 하위 30% 제외 / F2 이익 증가 상위 50% 만 / F3 발표 반응 하위 30% 제외 / F4 발표 반응 상위 50% 만
[다] v6.4 신호에 [가] 의 신호를 더한다 (같은 8종목 한도): R1, R2, G1, G2, G4 다섯 가지만
기간: 반응만 쓰는 것 2011~17 / 2018~26, 이익을 쓰는 것 2016~20 / 2021~26.
합격: 두 기간 모두 계좌 연수익과 샤프가 지금 운영(v6.4)보다, 그리고 지수만 있는 계좌보다 높음 + 지금 운영 대비 월 t >= 2.9 (2~2.9 단서, 20가지를 봄) + 매수를 3거래일 늦춰도 지금 운영보다 높음.
한계: '매출액·손익구조 30% 변경' 공시는 자료에 없음(잠정실적과 정기보고서만). 월별 영업실적 공시가 섞일 수 있음(40일 간격으로 걸러 냄). 제출 시각을 몰라 하루 더 기다림.
결과를 보기 전에 고친 것(실제 운영과 다르던 점): [나] 는 거른 뒤에 중복 신호를 정리, [다] 는 이미 보유 중인 종목을 또 사지 않음.
"""
import pickle

import numpy as np
import pandas as pd

import audit_value as AV
import bt3
import bt3_data as B3
import full_rules as FR
import reval as V
from backtest import COST, indicators
from beat_index import met

PR = [("11~17", "2011", "2017"), ("18~26", "2018", "2026")]
PG = [("16~20", "2016", "2020"), ("21~26", "2021", "2026")]


def main():
    pd.set_option("display.width", 230)
    S, meta = FR.rules(legacy=True), B3.kr_meta()        # 2026-12-24 기록 재현용 (이전 계산)
    mk = meta["market"].map({"KOSPI": "KS", "KOSDAQ": "KQ"})
    px = B3.kr_full()
    ic = bt3._index_close("KR").dropna()
    B = {k: FR.sleeve(S, k) for k in S}
    base = FR.account(B)
    got, oseq = {}, V.seq

    def keep(t, ex, d=True):
        got["t"] = t
        return oseq(t, ex, d)
    V.seq = keep
    raw, now = {}, {}
    ends = lambda t: t.assign(exit_date=t["d_E5"], exit_px=t["x_E5"])
    for k in ("KS", "KQ"):
        FR.live_trades(k, S, meta, legacy=True)
        raw[k] = got["t"]
        now[k] = ends(oseq(raw[k], "E5"))
    V.seq = oseq

    def acct(T):
        R = dict(B)
        n = 0
        for k in ("KS", "KQ"):
            t = T[k]
            n += int((t["entry_date"] >= "2011").sum())
            if len(t):
                R[k] = AV.sim("KR", t, px, ic, (1 + B[k]).cumprod(), True, .01, 8)[0].pct_change().reindex(B[k].index).fillna(0)
        return FR.account(R), n
    live, _ = acct(now)

    E = pickle.load(open(bt3.OUT / "kr_earn_events.pkl", "rb"))
    R, G = E["R"], E["G"]
    import earn_pullback as EP
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        EP.main("KR")
    cal, pev = EP.REC["_cal"], EP.REC["_ev"]
    IND = {}

    def ind(s):
        if s not in IND:
            x = indicators(px[s])
            x["s100"] = x["c"].rolling(100).mean()
            IND[s] = (x.index, {c: x[c].values for c in x.columns})
        return IND[s]

    def trades(items, late=0):
        """items: (종목, 매수일(cal 위치), 위험 백분위, RS) -> 지금 개별주와 같은 손절·청산을 붙인 거래"""
        out = []
        for s, b, v, rs in items:
            k = mk.get(s)
            if k not in ("KS", "KQ") or (k == "KS" and not v <= .6) or b + late >= len(cal):
                continue
            d, a = ind(s)
            j = d.searchsorted(cal[b + late])
            if j >= len(d) or j < 60 or not a["o"][j] > 0:
                continue
            p = a["o"][j]
            xp, x = V.exits(a, j, p, p * .92)["E5"]
            out.append(dict(sym=s, k=k, i=j, k_E5=x, entry_date=d[j], entry_px=p, stop=p * .92, stop_pct=.08, rs=rs, exit_px=xp, exit_date=d[x], ret_E5=xp / p - 1 - COST["KR"]))
        t = pd.DataFrame(out)
        if not len(t):
            return {"KS": t, "KQ": t}
        t = t.sort_values(["sym", "i"]).reset_index(drop=True)
        kq = t[t["k"] == "KQ"]
        kq = kq[S["KQ"]["w"].reindex(kq["entry_date"], method="ffill").fillna(0).values > 0]
        return {"KS": V.seq(t[t["k"] == "KS"], "E5", False), "KQ": V.seq(kq, "E5", False)}
    np_ = lambda e: ~e["lead"] & ~e["was"] & e["rs"].between(40, 80)
    it = lambda e, q: [(s, d + 2, v, r) for s, d, v, r in zip(e["s"][q], e["d"][q], e["vol"][q], e["rs"][q])]
    A = {"R1 반응 상위 10%": (it(R, R["p_car"] >= .9), PR), "R2 〃·되기 전": (it(R, (R["p_car"] >= .9) & np_(R)), PR), "R3 〃·이미 주도주": (it(R, (R["p_car"] >= .9) & R["lead"]), PR),
         "G1 이익 증가 상위 10%": (it(G, G["p_g"] >= .9), PG), "G2 〃·되기 전": (it(G, (G["p_g"] >= .9) & np_(G)), PG), "G3 흑자 전환": (it(G, G["turn"].astype(bool)), PG),
         "G4 이익·반응 상위 30%·되기 전": (it(G, (G["p_g"] >= .7) & (G["p_car"] >= .7) & np_(G)), PG)}
    for k, n in (("D1", "절반 되돌림"), ("D2", "고점 -8%"), ("D3", "50일선 근처"), ("D4", "눌린 뒤 반등")):
        A[f"{k} 급등 뒤 {n}"] = ([(pev["s"][i], b, pev["vol"][i], pev["rs"][i]) for i, b in EP.REC["_B"][k]], PR)

    def recent(e, col):
        """v6.4 거래마다 신호 전 마지막 발표(반응까지 다 나온 것, 120일 안)의 백분위"""
        by = {s: (cal[np.minimum(x["d"].values + 1, len(cal) - 1)], x[col].values) for s, x in e.groupby("s")}
        f = {}
        for k in raw:
            v = []
            for s, sd in zip(raw[k]["sym"], raw[k]["sig_date"]):
                z = np.nan
                if s in by:
                    j = by[s][0].searchsorted(sd, side="right") - 1
                    if j >= 0 and (sd - by[s][0][j]).days <= 120:
                        z = by[s][1][j]
                v.append(z)
            f[k] = np.array(v, float)
        return f
    gg, rr = recent(G, "p_g"), recent(R, "p_car")
    print("v6.4 거래 중 최근 실적이 있는 비율:", {k: f"이익 {np.isfinite(gg[k][(raw[k].entry_date >= '2016').values]).mean():.0%} 반응 {np.isfinite(rr[k][(raw[k].entry_date >= '2011').values]).mean():.0%}" for k in raw})
    cut = lambda f, q: {k: ends(V.seq(raw[k][~np.isfinite(f[k]) | q(f[k])], "E5")) for k in raw}
    assert all(cut(gg, lambda x: x > -1)[k].equals(now[k]) for k in now)       # 아무것도 안 거르면 지금 운영과 같아야 함
    Fz = {"F1 이익 증가 하위 30% 제외": (gg, lambda x: x >= .3, PG), "F2 이익 증가 상위 50% 만": (gg, lambda x: x >= .5, PG), "F3 발표 반응 하위 30% 제외": (rr, lambda x: x >= .3, PR), "F4 발표 반응 상위 50% 만": (rr, lambda x: x >= .5, PR)}

    mo = lambda r, lo: (1 + r.loc[lo:]).resample("ME").prod() - 1
    f = lambda x: "{:.1f}%({:.0f}) {:.2f}".format(x[0] * 100, x[1] * 100, x[2])

    def one(t):
        """같은 종목을 보유 중이면 새 신호는 무시 (같은 날이면 v6.4 신호가 먼저)"""
        keep, end = [], {}
        for i, s, a, b in t.reset_index()[["index", "sym", "entry_date", "exit_date"]].sort_values(["entry_date", "index"]).itertuples(index=False):
            if s not in end or a > end[s]:
                keep.append(i)
                end[s] = b
        return t.loc[sorted(keep)]

    def row(nm, T, P, late=None):
        a, n = acct(T)
        c, l0, i0 = ([met(x.loc[lo:hi]) for _, lo, hi in P] for x in (a, live, base))
        beat = lambda z: all(x[0] > y[0] and x[2] > y[2] for x, y in zip(c, z))
        t = FR.tt(mo(a, P[0][1]) - mo(live, P[0][1]))
        lt = None if late is None else all(met(acct(late)[0].loc[lo:hi])[0] > y[0] for (_, lo, hi), y in zip(P, l0))
        w = beat(l0) and beat(i0)
        x = pd.concat([T["KS"], T["KQ"]])
        x = x[x["entry_date"] >= P[0][1]]
        return {"방법": nm, "앞": f(c[0]), "뒤": f(c[1]), "지금 운영 대비 t": round(t, 1), "지수만 대비 t": round(FR.tt(mo(a, P[0][1]) - mo(base, P[0][1])), 1), "거래": len(x), "거래당": f"{x['ret_E5'].mean() * 100:+.1f}%",
                "3일 늦춤": "-" if lt is None else "O" if lt else "X", "판정": ("합격" if t >= 2.9 and lt is not False else "단서" if t >= 2 else "둘 다 위") if w else "-"}
    for P in (PR, PG):
        print("\n기간", [p[0] for p in P], "| 지금 운영(v6.4):", " / ".join(f(met(live.loc[a:b])) for _, a, b in P), "| 지수만:", " / ".join(f(met(base.loc[a:b])) for _, a, b in P))
        rows = [row("[가] " + n, trades(i), P, trades(i, 3)) for n, (i, q) in A.items() if q is P]
        rows += [row("[나] " + n, cut(x, q), P) for n, (x, q, p) in Fz.items() if p is P]
        for n in ("R1 반응 상위 10%", "R2 〃·되기 전", "G1 이익 증가 상위 10%", "G2 〃·되기 전", "G4 이익·반응 상위 30%·되기 전"):
            if A[n][1] is P:
                def both(late):
                    t = trades(A[n][0], late)
                    return {k: one(pd.concat([now[k], t[k]], ignore_index=True)) for k in now}
                rows.append(row("[다] v6.4 + " + n, both(0), P, both(3)))
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
