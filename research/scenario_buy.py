"""시나리오로 주도주를 미리 살 수 있나 (2026-12-24 사용자 질문). python research/scenario_buy.py

결과 전에 고정
시나리오 점수: scenario3 최종 구성 (3·6개월 업종 순위 평균). 매월 말 판단, 다음 거래일 종가 매수, 3개월 보유(매월 1/3), 상위 20종목 동일가중, 비용 미국 0.1% 한국 0.25%
신호 (언제 어느 시나리오를 살까)
  A 다음 후보: 지금 2등 시나리오
  B 역전: 도전자가 1등을 앞섰지만 아직 공식 교체 전이거나 막 교체된 달 (바뀔 조짐). 없으면 지수
  C 떠오름: 3개월 전보다 점수가 가장 많이 오른 시나리오 (순위 무관)
  D 원인 확인: 원인 변수(시장·유가·구리·금리)가 3개월간 유리하게 움직였는데 점수는 아직 0.6 미만인 시나리오 (원인이 먼저, 주가는 나중)
  E 1등 시나리오 (비교용: 이미 주도)
종목 (그 시나리오 안에서 무엇을)
  전단계 = RS 50~80 이고 최근 6개월 주도주였던 적 없음, 200일선 위 / 주도주 = 추세+RS80 / 아무거나 = 그 시나리오 전 종목
  한국은 위험 등급 1~3 만 (이미 확인된 거르기)
비교: 같은 종목군을 시나리오 없이 전체에서 산 경우 (시나리오가 더해 주는 것) 와 지수
합격: 검증 2010~17, 시험 2018~26 모두에서 1) 시나리오 없이 산 것보다 높고 합친 월 t >= 2  2) 지수보다 연수익과 샤프가 높음  3) 매매 날짜 +10일에서도 방향 같음
15개 조합을 보므로 하나가 우연히 넘을 수 있음 -> 1)의 t 는 2.9 이상이어야 '확실' (다중 비교 보정), 2~2.9 는 '단서'
추가: 시나리오가 바뀐 뒤 6개월 동안 새 주도주 중 몇 %가 바뀌기 전에 이미 그 시나리오 안에 있었나, 전단계 종목이 주도주가 될 확률이 시나리오로 높아지나
"""
import contextlib
import io
import pickle

import numpy as np
import pandas as pd

import bt3
import pre_leader as PL
import reval as V
import scenario as SC
import scenario2 as S2
import scenario3 as S3
from beat_index import met

P = [("2000~09", "2000", "2009"), ("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026")]


def scen(m, me, daily):
    """날짜 me 마다 시나리오 점수. daily: 업종 일별 시장 대비 수익"""
    g = {k: [i for i in v if i in daily.columns] for k, v in S3.final(m).items()}
    c = daily.fillna(0).cumsum()
    ok = daily.notna().rolling(126).sum() > 80
    r = lambda n: (c - c.shift(n)).where(ok).reindex(me)
    s = sum(pd.DataFrame({k: r(n).rank(axis=1, pct=True)[v].mean(axis=1) for k, v in g.items()}) for n in (63, 126)) / 2
    return s, g


def run(m, off):
    D = pickle.load(open(bt3.OUT / (f"pre_leader_{m}_{off}.pkl" if off else f"pre_leader_{m}.pkl"), "rb"))
    U, rs, me, C = D["U"], D["rs"], D["me"], D["close"]
    sec = D["sec"]
    # 업종 일별 수익 (그달 말 거래대금 통과 종목만, 동일가중, 전체 평균 대비)
    lr = np.log(C / C.shift(1)).clip(-.4, .4)
    ok = U.reindex(C.index).ffill().fillna(False).astype(bool)
    x = lr.where(ok)
    mk = x.mean(axis=1)
    cols = [c for c in C.columns if c in sec.index]
    groups = {k: [i for i in v] for k, v in S3.final(m).items()}
    use = {i for v in groups.values() for i in v}
    alln = sorted(set(sec[cols]))
    daily = pd.DataFrame({n: (x[[c for c in cols if sec[c] == n]].mean(axis=1) - mk).where(ok[[c for c in cols if sec[c] == n]].sum(axis=1) >= 3) for n in alln})
    s, g = scen(m, me, daily)
    s = s.loc["1997":]
    lead = S2.smooth(s, 0.10)
    rk = s.rank(axis=1, ascending=False)
    inv = {i: k for k, v in g.items() for i in v}
    of = pd.Series({c: inv.get(sec[c]) for c in cols}).reindex(C.columns)
    dr = SC.drivers(m)
    d3 = dr.rolling(3).sum()
    z = d3 / d3.rolling(120, min_periods=36).std()
    ch = s - s.shift(3)
    pick = {k: pd.Series(None, index=s.index, dtype=object) for k in "ABCDE"}
    for i, t in enumerate(s.index):
        r = s.loc[t].dropna()
        if len(r) < 4 or lead[t] is None:
            continue
        L = lead[t]
        nx = r.drop(L).idxmax()
        pick["A"][t] = [nx]
        prev = lead.iloc[i - 1] if i else L
        if r[nx] > r[L]:
            pick["B"][t] = [nx]
        elif L != prev:
            pick["B"][t] = [L]
        c = ch.loc[t].dropna()
        if len(c):
            pick["C"][t] = [c.idxmax()]
        q = []
        p = pd.Period(t, "M") - (1 if t.day < 20 else 0)      # 월중 판단이면 지난달까지의 원인만
        for k in r.index:
            if k in SC.DRIVER and p in z.index:
                v, sg = SC.DRIVER[k][0]
                if sg * z.at[p, v] > 0.5 and r[k] < 0.6:
                    q.append(k)
        if q:
            pick["D"][t] = q
        pick["E"][t] = [L]
    vol = D["F"]["변동성"].where(U).rank(axis=1, pct=True)
    safe = (vol <= 0.6) if m == "KR" else True
    pre = U & (rs < 80) & (rs >= 50) & ~D["was"] & (D["F"]["200일선거리"] > 0) & safe
    K = {"전단계": pre, "주도주": U & D["lead"] & safe, "아무거나": U & safe}
    inS = {}
    for k in "ABCDE":
        M = pd.DataFrame(False, U.index, U.columns)
        for t, v in pick[k].items():
            if isinstance(v, list):
                M.loc[t] = of.isin(v).values
        inS[k] = M
    ix = V.index_tr(m).reindex(C.index).ffill().pct_change()
    cost = 0.001 if m == "US" else 0.0025
    base = {n: PL.port(D, rs, q, 20, 3, cost)[0] for n, q in K.items()}
    out = {}
    for k in "ABCDE":
        for n, q in K.items():
            r = PL.port(D, rs, q & inS[k], 20, 3, cost)[0]
            out[(k, n)] = r.where(r.notna(), ix)            # 해당 없으면 지수 보유
    info = None
    if off == 0:
        will = D["will"]
        f = lambda mask, a, b: np.nanmean(will.loc[a:b].where(mask.loc[a:b]).values.astype(float)) * 100
        info = {pn: {"전단계 전체": round(f(pre, a, b)), **{k: round(f(pre & inS[k], a, b)) for k in "ABCDE"}} for pn, a, b in P}
        # 시나리오 교체 뒤 새 주도주는 어디서 나왔나
        hit, basep = [], []
        for i in range(1, len(s.index) - 6):
            if lead.iloc[i] != lead.iloc[i - 1] and lead.iloc[i] is not None:
                t = s.index[i]
                new = pre.loc[t] & (will.loc[t] == True)  # noqa: E712
                if new.sum() >= 5:
                    hit.append((of[new[new].index] == lead.iloc[i]).mean())
                    basep.append((of[pre.loc[t][pre.loc[t]].index] == lead.iloc[i]).mean())
        info["교체 뒤 새 주도주 중 새 1등 시나리오 비율"] = f"{np.mean(hit) * 100:.0f}% (그 시나리오의 평소 비중 {np.mean(basep) * 100:.0f}%), 교체 {len(hit)}번"
        info["지금"] = {k: v.iloc[-1] for k, v in pick.items()}
    return base, out, ix, info


def main():
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", 30)
    NM = {"A": "A 다음 후보(2등)", "B": "B 바뀔 조짐", "C": "C 떠오름", "D": "D 원인 먼저", "E": "E 1등(이미)"}
    for m in ("US", "KR"):
        base, out, ix, info = run(m, 0)
        b2, o2, _, _ = run(m, 10)
        f = lambda r: {pn: "{:.1f}%({:.0f}) {:.2f}".format(*[a * b for a, b in zip(met(r.loc[lo:hi].fillna(0)), (100, 100, 1))]) for pn, lo, hi in P}
        mo = lambda r: (1 + r.loc["2010":].fillna(0)).resample("ME").prod() - 1
        tt = lambda d: d.mean() / (d.std() / np.sqrt(len(d)))
        rows = [{"방법": "지수", **f(ix)}] + [{"방법": f"시나리오 없이 · {n}", **f(r)} for n, r in base.items()]
        for (k, n), r in out.items():
            c = [met(r.loc[lo:hi].fillna(0)) for _, lo, hi in P[1:]]
            i0 = [met(ix.loc[lo:hi].fillna(0)) for _, lo, hi in P[1:]]
            b0 = [met(base[n].loc[lo:hi].fillna(0)) for _, lo, hi in P[1:]]
            t = tt(mo(r) - mo(base[n]))
            t2 = tt(mo(o2[(k, n)]) - mo(b2[n]))
            ok1 = all(a[0] > b[0] for a, b in zip(c, b0)) and t >= 2
            ok2 = all(a[0] > b[0] and a[2] > b[2] for a, b in zip(c, i0))
            rows.append({"방법": f"{NM[k]} · {n}", **f(r), "없이 산 것 대비 t": round(t, 1), "+10일 t": round(t2, 1), "지수 대비 t": round(tt(mo(r) - mo(ix)), 1), "1시나리오 2지수 3날짜": ("O" if ok1 else "X") + ("O" if ok2 else "X") + ("O" if t * t2 > 0 and abs(t2) > .5 else "X")})
        print(f"\n===== {m}: 연수익(최대낙폭) 샤프, 비용 포함")
        print(pd.DataFrame(rows).fillna("").to_string(index=False))
        print("전단계 종목이 6개월 안에 주도주가 된 비율 %:")
        for k, v in info.items():
            print("  ", k, v)


if __name__ == "__main__":
    main()
