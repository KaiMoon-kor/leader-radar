"""한국 '저위험 주도주' 모델 최종 확인. python research/lowrisk_leader.py
모델 (2026-12-24 고정): 추세 조건 + RS 80 + 위험 등급 1~3 (120일 변동성이 전 종목 하위 60%). 해당 종목 전부(최대 20, RS 높은 순) 동일가중, 매달 1/3 씩 바꿔 3개월 보유, 편도 0.25%.
확인: 매매 날짜 +0/+5/+10/+15 거래일 네 가지. 코스피(배당 근사)와 비교. 검증·시험 모두 수익과 샤프가 높고 합친 월 t >= 2 면 '지수를 이기는 모델',
      수익은 높지만 t 가 2 미만이면 '도움은 되지만 지수 대비 우위는 미확정' 으로 적는다.
"""
import pickle

import numpy as np
import pandas as pd

import bt3
import pre_leader as PL
import reval as V
from beat_index import met

P = [("2000~09", "2000", "2009"), ("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026"), ("2010~26", "2010", "2026")]
f = lambda r: {pn: "{:.1f}% ({:.0f}%) {:.2f}".format(*[a * b for a, b in zip(met(r.loc[lo:hi]), (100, 100, 1))]) for pn, lo, hi in P}


def main():
    pd.set_option("display.width", 230)
    R, G = {}, {}
    for off in (0, 5, 10, 15):
        p = bt3.OUT / (f"pre_leader_KR_{off}.pkl" if off else "pre_leader_KR.pkl")
        if not p.exists():
            PL.feats(("KR",), off)
        D = pickle.load(open(p, "rb"))
        g = D["F"]["변동성"].where(D["U"]).rank(axis=1, pct=True)
        lead = D["U"] & D["lead"]
        R[off] = PL.port(D, D["rs"], lead & (g <= 0.6), 20, 3, 0.0025)[0].fillna(0)
        G[off] = PL.port(D, D["rs"], lead & (g > 0.6), 20, 3, 0.0025)[0].fillna(0)
        if off == 0:
            D0, L0 = D, lead & (g <= 0.6)
            low = PL.port(D, -g, D["U"], 20, 3, 0.0025)[0].fillna(0)
            for c in (0.4, 0.5, 0.7):
                R[f"등급선 {c:.0%}"] = PL.port(D, D["rs"], lead & (g <= c), 20, 3, 0.0025)[0].fillna(0)
            R["1개월 보유"] = PL.port(D, D["rs"], lead & (g <= 0.6), 20, 1, 0.0025)[0].fillna(0)
            R["6개월 보유"] = PL.port(D, D["rs"], lead & (g <= 0.6), 20, 6, 0.0025)[0].fillna(0)
            con = PL.port(D, D["rs"], lead & (g <= 0.6), 20, 3, 0.0025)[1]
            top = sorted(con, key=con.get, reverse=True)[:5]
            R["기여 상위 5 뺌"] = PL.port(D, D["rs"], lead & (g <= 0.6), 20, 3, 0.0025, top)[0].fillna(0)
    ix = V.index_tr("KR").reindex(D0["close"].index).ffill().pct_change()
    ic = bt3._index_close("KR").reindex(D0["close"].index).ffill()
    up = (ic > ic.rolling(200).mean()).shift(1).fillna(False).astype(bool)
    mix = pd.DataFrame({k: R[k] for k in (0, 5, 10, 15)}).mean(axis=1)
    bad = pd.DataFrame(G).mean(axis=1)
    rows = [{"계좌": "코스피 (배당 근사)", **f(ix)}] + [{"계좌": f"저위험 주도주 월말+{k}일" if isinstance(k, int) else f"  {k}", **f(v)} for k, v in R.items()]
    rows += [{"계좌": "네 날짜 섞음", **f(mix)}, {"계좌": "  코스피 200일선 아래면 현금", **f(mix.where(up, 0))}, {"계좌": "고위험 주도주 (4·5등급)", **f(bad)}, {"계좌": "주도주 무관, 가장 덜 흔들리는 20", **f(low)}]
    print(pd.DataFrame(rows).to_string(index=False))
    m = lambda r: (1 + r.loc["2010":]).resample("ME").prod() - 1
    for n, r, b0 in (("저위험 - 코스피", mix, ix), ("저위험 - 고위험", mix, bad)):
        e = m(r) - m(b0)
        print(f"  {n}: 월 {e.mean() * 100:+.2f}%p t {e.mean() / (e.std() / np.sqrt(len(e))):+.1f}")
    b = np.polyfit(m(ix).fillna(0), m(mix).fillna(0), 1)
    z = m(mix) - b[0] * m(ix) - b[1]
    print(f"  코스피에 대한 베타 {b[0]:.2f}, 알파 연 {b[1] * 1200:+.1f}% (t {b[1] / (z.std() / np.sqrt(len(z))):+.1f}); 월 종목 수 중앙 {int(L0.loc['2010':].sum(axis=1).median())}")
    y = pd.concat([mix, bad, ix], axis=1).loc["2000":]
    print("  해마다 (저위험/고위험/코스피 %):", {int(k): "/".join(f"{((1 + v.iloc[:, j]).prod() - 1) * 100:.0f}" for j in range(3)) for k, v in y.groupby(y.index.year)})


if __name__ == "__main__":
    main()
