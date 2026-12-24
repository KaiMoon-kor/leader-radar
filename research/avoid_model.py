"""'피해야 할 종목' 모델 시험. python research/avoid_model.py
pre_leader.py 의 점수(매년 과거로만 학습, 주가수준·크기 제외)를 종목 고르기가 아니라 거르기에 씀.

결과 전에 고정 (2026-12-24)
 1) 주도주(추세+RS80)를 점수 5등분: 다음 3개월 평균, -20% 이하 확률, +30% 이상 확률. 검증·시험 모두 아래에서 위로 갈수록 좋아지고, 1등급-5등급 차이 월 t >= 3 이면 '거르기 유효'
 2) 지금 한국 매수 규칙(수축 8% 이하, 매일 신호)의 거래에 직전 월말 점수를 붙여 전체 종목 중 상위 40% 만 남기면:
    검증·시험 모두 거래당 지수 초과가 양수, 합친 월 t >= 2, 계좌(유휴금 지수) 샤프가 두 기간 모두 지수보다 높으면 '한국 매매 모델' 로 채택
    못 넘으면 '거르기 경고' 로만 씀. 비율 30/50% 는 방향 확인용
 3) 미국도 같은 표 (참고)
 4) 특징을 가장 센 것 하나씩 빼도 1)이 유지되는지, 단순한 대용(변동성 낮음만) 과 비교
"""
import pickle

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import pre_leader as PL
import reval as V

P = [("2000~09", "2000", "2009"), ("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026")]


def nw(x, k=3):
    x = pd.Series(x).dropna()
    e = x - x.mean()
    v = (e @ e) / len(x) + 2 * sum((1 - j / k) * (e.values[j:] @ e.values[:-j]) / len(x) for j in range(1, k))
    return x.mean(), x.mean() / np.sqrt(v / len(x))


def main():
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    for m in ("KR", "US"):
        D = pickle.load(open(bt3.OUT / f"pre_leader_{m}.pkl", "rb"))
        S, B = PL.model(D)
        y = D["y"]
        ic = bt3._index_close(m).reindex(D["close"].index).ffill()
        pos = D["close"].index.get_indexer(D["me"])
        ixf = pd.Series([ic.iloc[i + 64] / ic.iloc[i + 1] - 1 if i + 64 < len(ic) else np.nan for i in pos], D["me"])

        def table(score, mask, title, show=True):
            q = np.ceil(score.where(mask).rank(axis=1, pct=True) * 5)
            rows, sp = [], {}
            for pn, lo, hi in P:
                for k in range(1, 6):
                    z = y.where(q == k).loc[lo:hi]
                    v = z.values.ravel()
                    v = v[np.isfinite(v)]
                    rows.append({"기간": pn, "등급": {1: "1 (나쁨)", 5: "5 (좋음)"}.get(k, str(k)), "평균": f"{z.mean(axis=1).mean() * 100:+.1f}%", "지수 대비": f"{(z.mean(axis=1) - ixf).loc[lo:hi].mean() * 100:+.1f}%",
                                 "중앙값": f"{np.median(v) * 100:+.1f}%", "-20% 이하": f"{(v <= -.2).mean() * 100:.0f}%", "+30% 이상": f"{(v >= .3).mean() * 100:.0f}%"})
                d = (y.where(q == 5).mean(axis=1) - y.where(q == 1).mean(axis=1)).loc[lo:hi]
                a, t = nw(d)
                sp[pn] = f"{a * 100:+.1f}%p (t {t:+.1f})"
            if show:
                print(f"\n### {m} {title}")
                print(pd.DataFrame(rows).pivot(index="등급", columns="기간").swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False).to_string())
            print(f"   {title}: 5등급-1등급 3개월 차이", sp)
        lead = D["U"] & D["lead"]
        table(S, lead, "주도주를 모델 점수로 5등분")
        table(S, D["U"], "전체 종목을 5등분", False)
        F0 = dict(D["F"])
        for k in (["변동성"], ["외국인비중"] if m == "KR" else ["고가근접"], ["고가근접", "저가대비", "고점후기간"]):
            D2 = {**D, "F": {a: b for a, b in F0.items() if a not in k}}
            table(PL.model(D2)[0], lead, f"특징 {'·'.join(k)} 뺌", False)
        table(-F0["변동성"], lead, "단순 대용: 변동성 낮은 순", False)

        T = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
        med = T[T["kind"] != "M0"].groupby("sig_date")["atrp"].median().rolling(250, min_periods=60).median()
        T["atrp_med"] = T["sig_date"].map(med)
        pr = S.where(D["U"]).rank(axis=1, pct=True)
        mi = pr.index.searchsorted(T["sig_date"].values, side="left") - 1      # 직전 월말 점수만
        ci = pr.columns.get_indexer(T["sym"])
        A = pr.values
        T["score"] = np.where((mi >= 0) & (ci >= 0), A[np.clip(mi, 0, None), np.clip(ci, 0, None)], np.nan)
        px = B3.us_full() if m == "US" else B3.kr_full()
        px = {s: px[s] for s in T["sym"].unique()}
        ctx = (px, bt3._index_close(m), V.index_tr(m))
        now = ["등급C제외", "손익비3+", "cz1.77+", "지수200일선위"] if m == "US" else ["등급C제외", "수축8이하"]
        rows = []
        for nm, sub in [("지금 규칙", T), ("점수 상위 40% 만", T[T["score"] >= 0.6]), ("  상위 30%", T[T["score"] >= 0.7]), ("  상위 50%", T[T["score"] >= 0.5]), ("  점수 하위 40% 만", T[T["score"] < 0.4])]:
            for kn, kinds in (("돌파 전만", ("P",)), ("돌파 포함", ("P", "B"))):
                try:
                    r, a, base = V.judge(m, f"{nm} · {kn}", sub.reset_index(drop=True), kinds, now, "E5", ctx, None)
                    rows.append({k: v for k, v in r.items() if k not in ("학습",)})
                except Exception as e:
                    rows.append({"규칙": f"{nm} · {kn}", "검증": repr(e)[:40]})
        print(f"\n### {m} 지금 매수 규칙에 점수를 붙이면 (거래당 지수 초과, 월 t, [거래수])")
        print(pd.DataFrame(rows).to_string(index=False))
        print("지수만:", {p: f"{v['연수익%']:.1f}% 샤프 {v['샤프']:.2f}" for p, v in base.items()})


if __name__ == "__main__":
    main()
