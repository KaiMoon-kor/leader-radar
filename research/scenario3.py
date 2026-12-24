"""시나리오 연구 3차: 전개 순서(다음 1등)와 최종 구성 확인. python research/scenario3.py

최종 구성: 금·안전자산을 산업·원자재에 합침 (뒤 구간 상관 +0.42). 판정 = 3·6개월 순위 평균, 도전자가 0.10 이상 앞설 때만 월말에 교체.
 F 1등이 바뀔 때 다음 1등이 특정 시나리오로 쏠리는가: 다음 1등을 '직전 점수 2등' / '앞 구간에서 가장 흔했던 다음' / '반대쪽 짝' 으로 맞힌 비율 vs 우연
 G 바뀌기 한두 달 전 신호: 1등과의 점수 차가 좁혀질 때(0.10 이내) 다음 2개월 안에 실제로 바뀔 확률
 H 최종 구성의 T1·T3 재확인, 시나리오별 1등이었던 달의 시장 수익(어떤 장에서 오는가)
"""
import numpy as np
import pandas as pd

import scenario as S
import scenario2 as S2


def final(m):
    g = {k: list(v) for k, v in S.PRIOR[m].items()}
    if "금·안전자산" in g:
        g["산업·원자재"] += g.pop("금·안전자산")
    return g


def main():
    for m in ("US", "KR"):
        x = S.excess(m)
        g = {k: [i for i in v if i in x.columns] for k, v in final(m).items()}
        s = ((S.score(x, g, 3)[0] + S.score(x, g, 6)[0]) / 2).loc["1994-10":"2026-11"]
        l = S2.smooth(s, 0.10).loc["1995-01":]
        i, o, *_ = S.stat(x, g, S.TEST)
        print(f"\n===== {m}: 묶음 안 {i:+.2f} / 밖 {o:+.2f}")
        for nm, p in (("앞", S.TRAIN), ("뒤", S.TEST)):
            d = S2.durations(l.loc[p[0]:p[1]])
            print(f"  {nm} 유지 중앙 {d.median():.0f}개월 평균 {d.mean():.1f}, 1등 횟수", l.loc[p[0]:p[1]].value_counts().to_dict())
        R = pd.DataFrame({k: x[v].mean(axis=1) for k, v in g.items()})
        C = R.loc[S.TRAIN[0]:S.TRAIN[1]].corr()
        ch = [(t, l.shift().at[t], l.at[t]) for t in l.index[1:] if l.at[t] != l.shift().at[t]]
        tr = [c for c in ch if str(c[0]) <= S.TRAIN[1]]
        te = [c for c in ch if str(c[0]) > S.TRAIN[1]]
        most = {k: pd.Series([b for _, a, b in tr if a == k]).mode().iloc[0] for k in {a for _, a, _ in tr}}
        hit = {"앞 구간의 흔한 다음": np.mean([most.get(a) == b for _, a, b in te]),
               "직전달 점수 2등": np.mean([s.loc[t - 1].drop(a).idxmax() == b for t, a, b in te]),
               "반대쪽 짝": np.mean([C[a].idxmin() == b for _, a, b in te])}
        base = pd.Series([b for *_, b in tr]).value_counts(normalize=True)
        print(f"F) 뒤 구간 교체 {len(te)}번. 다음 1등 맞힌 비율:", {k: f"{v * 100:.0f}%" for k, v in hit.items()}, f"우연 {100 / (len(g) - 1):.0f}%, 가장 흔한 것만 찍기 {np.mean([base.idxmax() == b for *_, b in te]) * 100:.0f}%")
        gap = pd.Series({t: s.at[t, l[t]] - s.loc[t].drop(l[t]).max() for t in l.index})
        soon = pd.Series({t: any(l.iloc[i + k] != l.iloc[i] for k in (1, 2)) for i, t in enumerate(l.index[:-2])})
        for nm, p in (("앞", S.TRAIN), ("뒤", S.TEST)):
            a, b = gap.loc[p[0]:p[1]].reindex(soon.index).dropna(), soon.loc[p[0]:p[1]]
            q = pd.cut(a, [-1, -0.0001, 0.05, 0.15, 1], labels=["이미 역전", "0~0.05", "0.05~0.15", "0.15+"])
            print(f"G) {nm} 1등과 2등 점수차별 2개월 안 교체 확률:", b.groupby(q, observed=True).agg(["mean", "size"]).round(2).to_dict("index"))
        D = S.drivers(m)
        a = D.groupby(l.reindex(D.index)).mean()
        print("H) 1등이었던 달의 평균 월 변화:")
        print((a * [100, 100, 100, 100, 100]).round(1).to_string())
        print("지금(11월 말):", l.iloc[-1], s.iloc[-1].round(2).to_dict())


if __name__ == "__main__":
    main()
