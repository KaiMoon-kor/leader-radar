"""국면별로 지금 규칙(v6.5)과 지수 보유를 비교 (2026-12-26 사용자 요청, 설명용. 규칙 선택에 쓰지 않음). python research/regime_view.py -> results/backtest/regime_view.json
국면 = 그 시장 지수의 전날 종가 (미국은 배분 판정과 같은 SPY). 수익 = 그 국면인 날들만 이어 붙인 연환산 수익 (원화, 비용 포함). 2005-06~
지금 규칙 = 지수 배분 + 한국 개별주 (미국 개별주는 참고용이라 없음). 지수 보유 = 1배 그대로.
"""
import contextlib, io, json, sys
from pathlib import Path
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import full_rules as FR
    import live_engine as LE
OUT = Path(__file__).resolve().parents[1] / "results" / "backtest" / "regime_view.json"
ST = ("상승장", "조정", "하락장")
LO = "2005-06-01"
ann = lambda r: float(np.exp(np.log1p(r).mean() * 252) - 1) * 100
def pack(m, **c):
    n = int(m.sum())
    t = lambda d: round(float(d.mean() / d.std() * np.sqrt(len(d))), 1) if n >= 20 and d.std() > 0 else None
    return {"n": n, "t": t((c["live"] - c["hold"])[m]), "ts": t((c["live"] - c["idx"])[m]), "share": round(float(m.mean()) * 100, 1), **{k: (round(ann(v[m]), 1) if n >= 20 else None) for k, v in c.items()}}
def full(r):
    a, b, c = FR.met(r); return [round(a * 100, 1), round(b * 100, 1), round(c, 2)]
def main():
    if "quick" not in sys.argv:                              # 엔진이 안 바뀌었을 때만 quick (검사는 live_engine.checks 로 따로)
        LE.checks()
    S = FR.rules(); B = {k: FR.sleeve(S, k) for k in S}
    L = {**B, **{k: LE.live(k, S)[0] for k in ("KS", "KQ")}}
    res = {"cells": {}, "steps": {}, "end": {}}
    for k in S:
        s = S[k].loc[LO:]; h, b, l = (x.reindex(s.index).fillna(0) for x in (S[k]["i"], B[k], L[k]))
        st = LE.stage(LE.ALLOC[k]).reindex(LE.ALLOC[k].index).shift(1).reindex(s.index, method="ffill")
        # 한국·미국 달력 차이: 그날보다 앞선 마지막 종가
        z = LE.stage(LE.ALLOC[k]); st = pd.Series(z.values[z.index.searchsorted(s.index) - 1], s.index)
        half = {"05~14": s.index < "2015", "15~26": s.index >= "2015"}
        res["cells"][k] = {}
        for x in ST:
            m = (st == x).values
            c = pack(m, hold=h, idx=b, live=l)
            c["w"] = round(float((s["w"] * s["L"])[m].mean()), 2)
            for p, q in half.items(): c[p] = pack(m & q, hold=h, idx=b, live=l)
            res["cells"][k][x] = c
        res["cells"][k]["전체"] = {"hold": full(h), "idx": full(b), "live": full(l)}
        res["cells"][k]["now"] = [str(z.index[-1].date()), z.iloc[-1]]
        yr, mth, w, hot = s.index.year, s.index.month, s["w"].values, s["hot"].values.astype(bool)
        if k == "US":
            up = (st != "하락장").values
            D = {"고물가 → 단기국채": hot, "200일선 위 · 홀수해 2배": ~hot & up & (s["L"] >= 2).values, "200일선 위 · 짝수해 1배": ~hot & up & (s["L"] < 2).values,
                 "200일선 아래 · 대피": ~hot & ~up & (w == 0), "VIX 30 → 지수 1/3": ~hot & ~up & (w > 0) & (w < .9), "시장 폭 급반등 → 전부": ~hot & ~up & (w >= .9)}
        elif k == "KS":
            up = (st != "하락장").values; hf = np.asarray((yr % 2 == 0) & (mth <= 9)); f = np.where(hf, w * 2, w)
            D = {"고물가 → 단기국채": hot, "200일선 위 · 지수 전부": ~hot & up & ~hf, "200일선 위 · 짝수해 1~9월 절반": ~hot & up & hf,
                 "200일선 아래 · 대피": ~hot & ~up & (f == 0), "VIX 30 → 지수 1/3": ~hot & ~up & (f > 0) & (f < .5), "공포 진정 → 지수 2/3": ~hot & ~up & (f > .5) & (f < .9)}
        else:
            D = {"홀수해 11~4월 · 2배": (w > 0) & (s["L"] >= 2).values, "짝수해 11~12월 · 1배": (w > 0) & (s["L"] < 2).values,
                 "짝수해 1~9월 · 대피": (w == 0) & np.asarray((yr % 2 == 0) & (mth <= 9)), "그 밖 5~10월 · 대피": (w == 0) & ~np.asarray((yr % 2 == 0) & (mth <= 9))}
        cov = sum(np.asarray(v).astype(int) for v in D.values())
        assert (cov == 1).all(), (k, np.unique(cov, return_counts=True))
        res["steps"][k] = {n: pack(np.asarray(v), hold=h, idx=b, live=l) for n, v in D.items()}
    A = {"hold": FR.account({k: S[k]["i"] for k in S}), "idx": FR.account(B), "live": FR.account(L)}
    A["spx"] = S["US"]["i"].loc[LO:]; A["kospi"] = S["KS"]["i"].loc[LO:]; A["kosdaq"] = S["KQ"]["i"].loc[LO:]
    res["acct"] = {n: full(r) for n, r in A.items()}
    res["years"] = {n: {int(y): round(float((1 + x).prod() - 1) * 100, 1) for y, x in r.groupby(r.index.year)} for n, r in A.items()}
    c = A["hold"].index
    n_dn = sum((pd.Series(LE.stage(LE.ALLOC[k]).values[LE.ALLOC[k].index.searchsorted(c) - 1], c) == "하락장").astype(int) for k in S)
    res["joint"] = {str(i): pack((n_dn == i).values, **{n: A[n] for n in ("hold", "idx", "live")}) for i in range(4)}
    EP = {"2007-11~2009-02 금융위기": ("2007-11", "2009-02"), "2011-08~2011-09 유럽 위기": ("2011-08", "2011-09"), "2018-10~2018-12 긴축": ("2018-10", "2018-12"), "2020-02~2020-03 코로나": ("2020-02", "2020-03"), "2022 고물가": ("2022", "2022")}
    res["eps"] = {n: {q: round(float((1 + A[q].loc[a:b]).prod() - 1) * 100, 1) for q in A} for n, (a, b) in EP.items()}
    w = lambda r: (1 + r).cumprod().resample("ME").last()
    res["curve"] = {"d": [str(x.date())[:7] for x in w(A["hold"]).index], **{n: [round(float(x), 3) for x in w(A[n])] for n in ("hold", "idx", "live")}}
    res["span"] = [str(c[0].date()), str(c[-1].date())]
    y = res["years"]
    res["lost"] = [k for k in y["live"] if y["live"][k] < y["hold"][k]]
    OUT.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for a in ("cells", "steps"):
        for k in S:
            print("\n##", a, k)
            for n, v in res[a][k].items(): print("  ", n, v)
    for a in ("acct", "lost", "joint", "eps", "span"): print("\n##", a, json.dumps(res[a], ensure_ascii=False))
if __name__ == "__main__":
    main()
