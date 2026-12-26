"""코스피·코스닥 조정장에 지수 비중을 줄이면? 전체 규칙 계좌 (2026-12-26 사용자 지시)
python research/pullback_cut.py KS ; python research/pullback_cut.py KQ (동시에 돌려도 됨) ; python research/pullback_cut.py sum

===== 결과 전에 고정 =====
계좌 = live_engine 의 지금 운영(v6.5): 세 칸 1/3, 1월 재조정, 칸별 지수 규칙(고물가 포함), 한국 개별주, 미국 개별주 없음(참고용).
조정장 = 그 시장 지수의 전날 종가가 200일선 위·50일선 아래. 그날 그 칸의 지수 비중만 바꾸고 줄인 몫은 대피 자산(IEF 50 + 방어주 50)으로.
 고물가 단기국채 기간은 그대로. 코스피 짝수해 1~9월은 이미 절반인 비중에 다시 곱함. 코스닥은 달력 보유 기간 안에서만 줄임(2배인 날은 2배 비중을 줄임).
 개별주 규칙은 그대로 (코스피는 모든 국면, 코스닥은 달력 보유 기간).
시험 6가지: 코스피 / 코스닥 / 둘 다 × 절반 / 전부 대피
합격: 2005~09, 2010~17, 2018~26 세 구간 모두 계좌 연수익과 샤프가 지금 운영보다 높음 + 월 수익 차이 t >= 2.9 (2~2.9 단서)
     + 하루 늦게 옮겨도, 50일선을 40일·60일로 바꿔도 전체 기간 연수익과 샤프가 지금 운영보다 높음.
검사: 비중을 안 바꾸면(1.0) 지금 운영과 완전히 같아야 함. 줄인 날은 모두 조정장이어야 함.
미리 아는 것: 단순 시험(stage_check, 200일선만·현금)에서 샤프가 코스닥은 세 기간 모두, 코스피는 세 기간 중 두 번 줄이는 쪽이 나았음. 그래서 이 시험은 완전히 새로운 자료가 아님.
한계: 비용은 비중 변화의 0.1%, 세금 없음.
"""
import contextlib
import io
import pickle
import sys

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt3
    import full_rules as FR

P3 = [("05~09", "2005", "2009"), ("10~17", "2010", "2017"), ("18~26", "2018", "2026")]
CUT = {"절반": 0.5, "전부 대피": 0.0}
CASE = {"기본": (50, 0), "하루 늦게": (50, 1), "40일선": (40, 0), "60일선": (60, 0)}
F = lambda k: bt3.OUT / f"pullback_cut_{k}.pkl"


def one(k):
    with contextlib.redirect_stdout(io.StringIO()):
        import live_engine as LE
    S = FR.rules()
    c = LE.ALLOC[k]
    m2 = c.rolling(200, min_periods=150).mean()
    s0 = S[k]

    def cut(x, n, late):
        adj = ((c > m2) & (c <= c.rolling(n).mean())).values
        i = c.index.searchsorted(s0.index) - 1 - late        # 그날보다 앞선 마지막 종가
        a = np.where(i >= 0, adj[np.maximum(i, 0)], False) & ~s0["hot"].values.astype(bool)
        s = s0.copy()
        s["w"] = np.where(a, s["w"] * x, s["w"])
        if n == 50 and not late:
            st = LE.stage(c)
            assert set(st.values[i[a]]) <= {"조정"}
        return {**S, k: s}, a & (s0["w"].values > 0)
    out = {"US": FR.sleeve(S, "US"), "now": LE.live(k, S)[0], "idx": FR.sleeve(S, k)}
    assert (LE.live(k, cut(1.0, 50, 0)[0])[0] - out["now"]).abs().max() < 1e-12
    for nm, x in CUT.items():
        for cs, (n, late) in CASE.items():
            Z, a = cut(x, n, late)
            out[nm, cs] = LE.live(k, Z)[0]
            out[nm, cs, "idx"] = FR.sleeve(Z, k)
            if cs == "기본":
                a = pd.Series(a, s0.index).loc["2005-06-01":]
                out["days"] = (int(a.sum()), round(float(a.mean()), 3), int((a.astype(int).diff() == 1).sum()))
    pickle.dump(out, open(F(k), "wb"))
    print(k, "검사 통과. 비중을 줄인 날·비율·횟수", out["days"])


def total():
    R = {k: pickle.load(open(F(k), "rb")) for k in ("KS", "KQ")}
    acct = lambda a, b: FR.account({"US": R["KS"]["US"], "KS": a, "KQ": b})
    met = lambda r, a="2005", b="2026": FR.met(r.loc[a:b])
    f = lambda x: "{:.1f}%({:.0f}) {:.2f}".format(x[0] * 100, x[1] * 100, x[2])
    mo = lambda r: (1 + r).resample("ME").prod() - 1
    up = lambda x, y: x[0] > y[0] and x[2] > y[2]
    rows = []
    for tag, base_key in (("지금 운영", None), ("지수만", "idx")):
        g = lambda k, nm=None, cs="기본": R[k]["now" if base_key is None else "idx"] if nm is None else R[k][(nm, cs) if base_key is None else (nm, cs, "idx")]
        live = acct(g("KS"), g("KQ"))
        rows.append({"계좌": tag, "방법": "그대로", **{p: f(met(live, a, b)) for p, a, b in P3}, "전체": f(met(live))})
        for w, ks in (("코스피", ("KS",)), ("코스닥", ("KQ",)), ("둘 다", ("KS", "KQ"))):
            for nm in CUT:
                z = {cs: acct(*[g(k, nm, cs) if k in ks else g(k) for k in ("KS", "KQ")]) for cs in CASE}
                r = z["기본"]
                win = [up(met(r, a, b), met(live, a, b)) for _, a, b in P3]
                t = FR.tt(mo(r) - mo(live))
                rob = {cs: up(met(z[cs]), met(live)) for cs in CASE if cs != "기본"}
                v = ("합격" if t >= 2.9 and all(rob.values()) else "단서" if t >= 2 else "세 구간 위") if all(win) else "-"
                rows.append({"계좌": tag, "방법": f"{w} {nm}", **{p: f(met(r, a, b)) for p, a, b in P3}, "전체": f(met(r)), "t": round(t, 1),
                             "구간": "".join("O" if x else "X" for x in win), "늦게/40/60": "".join("O" if x else "X" for x in rob.values()), "판정": v if base_key is None else "(참고)"})
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    for k in R:
        n = R[k]["now"]
        print(k, "칸만:", "그대로", f(met(n)), {nm: f(met(R[k][nm, "기본"])) for nm in CUT})
        print("   해마다 차이 %p (전부 대피 - 그대로):", {int(y): round(float((1 + a).prod() - (1 + b).prod()) * 100, 1) for (y, a), (_, b) in zip(R[k]["전부 대피", "기본"].loc["2005-06":].groupby(lambda d: d.year), n.loc["2005-06":].groupby(lambda d: d.year))})


if __name__ == "__main__":
    total() if sys.argv[1] == "sum" else one(sys.argv[1])
