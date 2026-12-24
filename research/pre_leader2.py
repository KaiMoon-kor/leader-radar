"""2차 시험: 미국 '주도주 중 모델 점수 상위 20' (pre_leader.py 에서 거의 합격). python research/pre_leader2.py

결과 전에 고정 (2026-12-24)
 가) 매매 날짜를 월말 +0/+5/+10/+15 거래일로 바꿔 특징·학습·매매를 모두 다시. 네 날짜 모두 검증·시험 연수익이 지수보다 높아야 함
 나) 네 날짜를 1/4씩 섞은 계좌(= 실제로는 매주 조금씩 매매)의 샤프가 검증·시험 모두 지수 이상
 다) 해마다 보유 종목의 2% 가 -80% 로 사라진다고 쳐도(생존 편향 보정) 검증·시험 모두 지수보다 높음
 라) 세금: 매년 실현이익에 22% (공제 없음, 가장 불리하게) 를 떼고도 지수(마지막에 한 번 22%) 보다 높은지. 못 넘으면 '큰 금액에는 부적합' 으로 적음
 마) 무작위 대조: 같은 주도주 중 무작위 20종목 200번 중 모델이 상위 5% 안
 가·나·다·마 를 모두 통과하면 '소액 위성 모델' 로 채택, 아니면 기록용으로만 씀
 추가로: 미국 칸(200일선+대피)에 20/30/50% 섞었을 때, 해마다 성적, 최대 손실, 무엇을 고르는 모델인지
"""
import pickle

import numpy as np
import pandas as pd

import bt3
import pre_leader as PL
import reval as V
from beat_index import met

P = [("2000~09", "2000", "2009"), ("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026"), ("2010~26", "2010", "2026")]


def main():
    pd.set_option("display.width", 230)
    R, last = {}, None
    for off in (0, 5, 10, 15):
        f = bt3.OUT / (f"pre_leader_US_{off}.pkl" if off else "pre_leader_US.pkl")
        if not f.exists():
            PL.feats(("US",), off)
        D = pickle.load(open(f, "rb"))
        S, B = PL.model(D)
        q = D["U"] & D["lead"]
        R[off] = PL.port(D, S, q, 20, 3, 0.001)[0]
        if off == 0:
            last = (D, S, B, q)
    D, S, B, q = last
    ix = V.index_tr("US").reindex(D["close"].index).ffill().pct_change()
    f = lambda r: {pn: "{:.1f}% ({:.0f}%) {:.2f}".format(*[a * b for a, b in zip(met(r.loc[lo:hi]), (100, 100, 1))]) for pn, lo, hi in P}
    mix = pd.DataFrame(R).mean(axis=1)
    haz = mix - 0.02 * 0.8 / 252
    rows = [{"계좌": "지수 (SPY 배당 포함)", **f(ix)}] + [{"계좌": f"월말 +{k}일", **f(v)} for k, v in R.items()] + [{"계좌": "네 날짜 섞음", **f(mix)}, {"계좌": " 〃 매년 2% 상폐 가정", **f(haz)}, {"계좌": " 〃 매년 4% 〃", **f(mix - 0.04 * 0.8 / 252)}]
    print(pd.DataFrame(rows).to_string(index=False))
    m = lambda r: (1 + r.loc["2010":]).resample("ME").prod() - 1
    for n, r in (("섞음", mix), ("2% 상폐", haz)):
        e = m(r) - m(ix)
        b = np.polyfit(m(ix).fillna(0), m(r).fillna(0), 1)
        res = m(r) - b[0] * m(ix) - b[1]
        print(f"  {n}: 지수 대비 월 {e.mean() * 100:+.2f}%p t {e.mean() / (e.std() / np.sqrt(len(e))):+.1f} | 베타 {b[0]:.2f}, 알파 연 {b[1] * 1200:+.1f}% t {b[1] / (res.std() / np.sqrt(len(res))):+.1f}")
    # 세금
    def tax(r, yearly, lo, hi):
        v, base = 1.0, 1.0
        x = r.loc[lo:hi].dropna()
        if not yearly:
            v = (1 + x).prod()
            return (v - 0.22 * max(v - 1, 0)) ** (252 / len(x)) - 1
        loss = 0.0
        for _, z in x.groupby(x.index.year):
            g = v * ((1 + z).prod() - 1)
            v += g - 0.22 * max(g, 0)                     # 미국 양도세는 손실 이월 없음
        return v ** (252 / len(x)) - 1
    print("  세금 뒤 연수익 (모델 매년 22% / 지수 마지막 한 번):", {pn: f"{tax(mix, True, lo, hi) * 100:.1f}% / {tax(ix, False, lo, hi) * 100:.1f}%" for pn, lo, hi in P[1:]})
    rng = np.random.default_rng(0)
    sh = []
    for _ in range(200):
        z = pd.DataFrame(rng.random(S.shape), S.index, S.columns)
        a = PL.port(D, z, q, 20, 3, 0.001)[0]
        sh.append([met(a.loc[lo:hi])[0] for _, lo, hi in P[1:]])
    sh = np.array(sh) * 100
    a = [met(R[0].loc[lo:hi])[0] * 100 for _, lo, hi in P[1:]]
    print("  무작위 주도주 20 (200번): 중앙값", np.median(sh, axis=0).round(1), "상위 5%", np.percentile(sh, 95, axis=0).round(1), "모델", np.round(a, 1), "순위 상위 %", ((sh >= np.array(a)).mean(axis=0) * 100).round(1))
    y = pd.concat([mix, ix], axis=1).loc["2000":]
    print("  해마다 (모델/지수 %):", {int(k): f"{((1 + v.iloc[:, 0]).prod() - 1) * 100:.0f}/{((1 + v.iloc[:, 1]).prod() - 1) * 100:.0f}" for k, v in y.groupby(y.index.year)})
    # 미국 칸에 섞기
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        import alloc_check as A
    core_w = A.parts(lambda k: False, False)["US"]
    fr = A.D.px["KRW=X"].reindex(core_w.index).ffill().pct_change().fillna(0)
    ic = bt3._index_close("US").reindex(core_w.index).ffill()
    up = (ic > ic.rolling(200).mean()).shift(1).reindex(core_w.index).fillna(False).astype(bool)
    k = (1 + mix.reindex(core_w.index).fillna(0)) * (1 + fr) - 1
    rows = [{"미국 칸 (원화)": "지금 규칙 100%", **f(core_w)}]
    for w in (0.2, 0.3, 0.5):
        rows.append({"미국 칸 (원화)": f"모델 {w:.0%} 항상 + 규칙", **f((1 - w) * core_w + w * k)})
        rows.append({"미국 칸 (원화)": f"모델 {w:.0%} 는 200일선 위에서만", **f(core_w + (w * (k - core_w)).where(up, 0))})
    print(pd.DataFrame(rows).to_string(index=False))
    F = D["F"]
    pick = S.where(q).rank(axis=1, ascending=False) <= 20
    z = {n: float((x.where(D["U"]).rank(axis=1, pct=True).where(pick).loc["2010":].mean(axis=1) - x.where(D["U"]).rank(axis=1, pct=True).where(q).loc["2010":].mean(axis=1)).mean() * 100) for n, x in F.items()}
    print("  고른 종목이 다른 주도주보다 (백분위 차이):", {a: round(b) for a, b in sorted(z.items(), key=lambda x: -abs(x[1]))[:12]})
    print("  최근 고른 종목:", D["me"][-1].date(), [c for c in S.iloc[-1].where(q.iloc[-1]).nlargest(20).index])
    pickle.dump({"mix": mix, "R": R}, open(bt3.OUT / "pre_leader2.pkl", "wb"))


if __name__ == "__main__":
    main()
