"""한국 '위험 등급' 최종 정의와 실전 효과. python research/risk_grade.py
정의 (결과 전에 고정, 2026-12-24): 최근 120거래일 일간 로그수익 표준편차를 그날 거래대금 통과 전 종목과 비교해 5등분.
 1등급 = 가장 덜 흔들림(안전) ... 5등급 = 가장 많이 흔들림(위험). 다른 재료는 쓰지 않음.
확인
 1) 등급별 주도주의 다음 3개월 (전 종목 기준 등급이라 등급별 종목 수가 다름)
 2) 실전: 매달 한국 주도주 중 아무거나 10종목(3개월 보유, 매월 1/3 교체, 비용 0.25%)을 산 사람 300명 vs 5등급을 피한 사람 vs 4·5등급을 피한 사람
 3) 계좌: 지수 배분 80% + 위 한국 주도주 20%
 4) 미국에서도 같은가 (참고)
판정: 4·5등급을 피한 쪽의 중앙값이 검증·시험 모두 더 높고, 최대 손실도 더 작으면 '실전 도움 있음'
"""
import contextlib
import io
import pickle

import numpy as np
import pandas as pd

import bt3
import pre_leader as PL
import reval as V
from beat_index import met

P = [("2000~09", "2000", "2009"), ("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026")]


def main():
    pd.set_option("display.width", 220)
    with contextlib.redirect_stdout(io.StringIO()):
        import alloc_check as A
    core = A.parts(lambda k: k % 2 == 1)
    core["US"] = A.parts(lambda k: k % 2 == 1, False)["US"]
    core = core.mean(axis=1)
    for m in ("KR", "US"):
        D = pickle.load(open(bt3.OUT / f"pre_leader_{m}.pkl", "rb"))
        U, lead, y = D["U"], D["U"] & D["lead"], D["y"]
        g = np.ceil(D["F"]["변동성"].where(U).rank(axis=1, pct=True) * 5).clip(1, 5)
        ix = V.index_tr(m).reindex(D["close"].index).ffill()
        pos = D["close"].index.get_indexer(D["me"])
        ixf = pd.Series([ix.iloc[i + 64] / ix.iloc[i + 1] - 1 if i + 64 < len(ix) else np.nan for i in pos], D["me"])
        rows = []
        for pn, lo, hi in P:
            for k in range(1, 6):
                z = y.where(lead & (g == k)).loc[lo:hi]
                v = z.values.ravel()
                v = v[np.isfinite(v)]
                rows.append({"기간": pn, "위험 등급": k, "월 종목": round(len(v) / max(len(z), 1), 1), "평균": f"{v.mean() * 100:+.1f}%", "지수 대비": f"{(z.sub(ixf.loc[lo:hi], axis=0)).stack().mean() * 100:+.1f}%", "중앙값": f"{np.median(v) * 100:+.1f}%",
                             "-20% 이하": f"{(v <= -.2).mean() * 100:.0f}%", "+30% 이상": f"{(v >= .3).mean() * 100:.0f}%"})
        print(f"\n### {m} 주도주의 위험 등급별 다음 3개월")
        print(pd.DataFrame(rows).pivot(index="위험 등급", columns="기간").swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False).to_string())
        if m == "US":
            continue
        rng = np.random.default_rng(0)
        cost, out, rec = 0.0025, [], {}
        sets = {"아무 주도주 10": lead, "5등급 피함": lead & (g <= 4), "4·5등급 피함": lead & (g <= 3), "4·5등급만": lead & (g >= 4)}
        for nm, q in sets.items():
            res, bl = [], []
            for _ in range(300):
                s = pd.DataFrame(rng.random(U.shape), U.index, U.columns)
                r = PL.port(D, s, q, 10, 3, cost)[0].fillna(0)
                res.append([x for _, lo, hi in P for x in met(r.loc[lo:hi])])
                if nm != "4·5등급만" and len(bl) < 60:
                    b = 0.8 * core + 0.2 * r.reindex(core.index).fillna(0)
                    bl.append([x for lo, hi in (("2010", "2017"), ("2018", "2026")) for x in met(b.loc[lo:hi])])
            a = np.median(np.array(res), axis=0)
            w = np.percentile(np.array(res), 10, axis=0)
            rec[nm] = np.array(res)
            o = {"고르는 방법": nm}
            for i, (pn, _, _) in enumerate(P):
                o[pn] = f"{a[3 * i] * 100:+.1f}% (낙폭 {a[3 * i + 1] * 100:.0f}%), 운 나쁜 10% {w[3 * i] * 100:+.1f}%"
            if bl:
                c = np.median(np.array(bl), axis=0)
                o["지수배분 80 + 이것 20"] = f"{c[0] * 100:.1f}%({c[1] * 100:.0f}) {c[2]:.2f} / {c[3] * 100:.1f}%({c[4] * 100:.0f}) {c[5]:.2f}"
            out.append(o)
        z = [met(core.loc[lo:hi]) for lo, hi in (("2010", "2017"), ("2018", "2026"))]
        print("\n한국 주도주를 아무거나 산 사람 300명의 연수익 중앙값")
        print(pd.DataFrame(out).to_string(index=False))
        print("코스피:", [f"{met(ix.pct_change().loc[lo:hi])[0] * 100:.1f}%" for _, lo, hi in P], "| 지수 배분 100%:", " / ".join(f"{a[0] * 100:.1f}%({a[1] * 100:.0f}) {a[2]:.2f}" for a in z))


if __name__ == "__main__":
    main()
