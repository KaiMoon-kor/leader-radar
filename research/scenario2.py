"""시나리오 연구 2차 (scenario.py 다음). python research/scenario2.py
묶음은 PRIOR 그대로(다듬은 것보다 뒤 구간에서 나았음).
 A 원래 묶음의 T2(원인), 묶음끼리의 반대 관계
 B 안정된 판정: 3·6개월 순위 평균(혼합) + '도전자가 m 이상 앞설 때만 교체'. 조합은 앞 구간(1995~2010)에서 고르고 뒤 구간에서 확인
 C 원인 확인: 1등일 때 내세운 원인도 최근 3개월 같은 방향이면 다음 3개월에 더 오래 가는가
 D 한국 묶음이 미국의 짝 묶음과 가장 닮았는가
 E 상태 이름(강해지는 중/약해지는 중)의 의미: 점수 변화가 다음 3개월 상대수익과 관계 있는가, 약한 쪽(하위 2개)은 계속 약한가
"""
import numpy as np
import pandas as pd

import scenario as S

TR, TE = S.TRAIN, S.TEST


def smooth(s, margin):
    cur, out = None, []
    for t, r in s.iterrows():
        r = r.dropna()
        if not len(r):
            out.append(None)
            continue
        b = r.idxmax()
        if cur is None or cur not in r.index or r[b] > r[cur] + margin:
            cur = b
        out.append(cur)
    return pd.Series(out, index=s.index)


def durations(x):
    return (x != x.shift()).cumsum().value_counts()


def main():
    keep = {}
    for m in ("US", "KR"):
        x = S.excess(m)
        g = {k: [i for i in v if i in x.columns] for k, v in S.PRIOR[m].items()}
        R = pd.DataFrame({k: x[v].mean(axis=1) for k, v in g.items()})
        keep[m] = R
        D = S.drivers(m)
        print(f"\n{'=' * 18} {m}")
        rows = []
        for k in g:
            a, b = S.reg(R[k].loc[TR[0]:TR[1]], D), S.reg(R[k].loc[TE[0]:TE[1]], D)
            r = {"시나리오": k}
            for v in D.columns:
                r[v] = " / ".join("-" if z is None else f"{z.at[v, 't']:+.1f}" for z in (a, b))
            rows.append(r)
        print("A) 원인 회귀 t값 (앞/뒤)")
        print(pd.DataFrame(rows).to_string(index=False))
        C = R.loc[TE[0]:TE[1]].corr().round(2)
        print("A) 묶음끼리 상관 (뒤 구간)")
        print(C.to_string())
        ins = {}
        for k, v in g.items():
            c = x.loc[TE[0]:TE[1], v].corr(min_periods=60).values
            ins[k] = round(np.nanmean(c[np.triu_indices(len(v), 1)]), 2) if len(v) > 1 else np.nan
        print("   묶음 안 상관(뒤):", ins)

        def mixed(w):
            return sum(S.score(x, g, k)[0] for k in w) / len(w)
        rows = []
        for w in ((3,), (6,), (3, 6), (1, 3, 6)):
            s = mixed(w)
            for mg in (0, 0.05, 0.1, 0.15):
                l = smooth(s.loc["1994-10":], mg).loc["1995-01":"2026-11"]
                r = {"창": w, "여유": mg}
                s3 = S.score(x, g, 3)[0]
                fw = R.rolling(3).sum().shift(-3)
                for nm, p in (("앞", TR), ("뒤", TE)):
                    q = l.loc[p[0]:p[1]]
                    top2 = np.mean([s3.loc[t].rank(ascending=False)[k] <= 2 for t, k in q.items()])
                    y = pd.Series([fw.at[t, k] - fw.loc[t].mean() for t, k in q.items()], index=q.index)
                    r[f"{nm} 유지(월)"] = f"{durations(q).median():.0f}/{durations(q).mean():.1f}"
                    r[f"{nm} 최근3개월 상위2 일치"] = f"{top2 * 100:.0f}%"
                    r[f"{nm} 다음3개월"] = f"{y.mean() * 100:+.2f} (t {S.nw_t(y, 3):+.1f})"
                rows.append(r)
        print("B) 판정 방식 비교")
        print(pd.DataFrame(rows).to_string(index=False))
        # C 원인 확인 (모든 시나리오-월 중 점수 상위 2개)
        s = mixed((3, 6)).loc["1995-01":"2026-11"]
        rk = s.rank(axis=1, ascending=False)
        d3 = D.rolling(3).sum()
        sd = d3.rolling(120, min_periods=36).std()
        fw = R.rolling(3).sum().shift(-3)
        rec = []
        for t in s.index:
            for k in g:
                if rk.at[t, k] <= 2 and k in S.DRIVER and t in d3.index:
                    v, sg = S.DRIVER[k][0]
                    z = d3.at[t, v] / sd.at[t, v] if np.isfinite(sd.at[t, v]) else np.nan
                    if np.isfinite(z):
                        rec.append((t, k, sg * z > 0.25, fw.at[t, k] - fw.loc[t].mean(), rk.shift(-3).at[t, k] <= 3 if t in rk.index[:-3] else np.nan))
        q = pd.DataFrame(rec, columns=["t", "k", "cause", "f", "stay"])
        for nm, p in (("앞", TR), ("뒤", TE)):
            z = q[(q.t >= pd.Period(p[0])) & (q.t <= pd.Period(p[1]))]
            a, b = z[z.cause], z[~z.cause]
            print(f"C) {nm}: 원인도 맞음 {len(a)}건 다음3개월 {a.f.mean() * 100:+.2f}%, 3개월 뒤에도 상위3 {a.stay.astype(float).mean() * 100:.0f}% | 가격만 {len(b)}건 {b.f.mean() * 100:+.2f}%, {b.stay.astype(float).mean() * 100:.0f}%")
        # E
        ch = s - s.shift(3)
        for nm, p in (("앞", TR), ("뒤", TE)):
            sl = slice(p[0], p[1])
            f = fw.reindex(s.index).loc[sl]
            f = f.sub(f.mean(axis=1), axis=0)
            hi, lo = rk.loc[sl] <= 2, rk.loc[sl] >= s.shape[1] - 1
            up = ch.loc[sl] > 0
            r = {k: f"{f.where(z).mean(axis=1).mean() * 100:+.2f} (t {S.nw_t(f.where(z).mean(axis=1), 3):+.1f})" for k, z in
                 {"상위2": hi, "상위2 & 강해짐": hi & up, "상위2 & 약해짐": hi & ~up, "하위2": lo, "하위2 & 강해짐": lo & up}.items()}
            print(f"E) {nm} 다음 3개월 상대수익%:", r)
    u, k = keep["US"], keep["KR"]
    print("\nD) 한국 묶음 vs 미국 묶음 월 초과수익 상관 (2011~)")
    j = pd.DataFrame({a: {b: k[a].loc[TE[0]:TE[1]].corr(u[b]) for b in u} for a in k}).round(2)
    print(j.to_string())


if __name__ == "__main__":
    main()
