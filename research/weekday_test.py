"""요일 효과 시험 (2026-12-24 사용자 질문). python research/weekday_test.py
결과 전에 고정: 금요일(신호) 우위가 진짜라면
  1) 학습·검증·시험 세 기간 모두에서 금요일이 나머지보다 좋아야 하고
  2) 필터를 뺀 신호, 그냥 주도주 사기(M0) 에서도 나타나야 하며 (요일은 필터와 무관한 원리이므로)
  3) 미국과 한국 모두에서 나타나야 한다
  4) 다섯 요일 중 가장 좋은 것을 고른 효과를 감안해야 한다: 요일 이름을 주 단위로 섞은 1,000번 중 '최고 요일 - 나머지' 가 실제보다 큰 비율(p)
"""
import numpy as np
import pandas as pd

import bt3
import reval as V

D = ["월", "화", "수", "목", "금"]


def main():
    pd.set_option("display.width", 250)
    rng = np.random.default_rng(0)
    for m in ("US", "KR"):
        T = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
        now = ["등급C제외", "손익비3+", "cz1.77+", "지수200일선위"] if m == "US" else ["등급C제외", "수축8이하"]
        sets = {"지금 규칙(돌파 전)": (("P",), now), "필터 없음(돌파 전)": (("P",), []), "그냥 주도주 사기": (("M0",), [])}
        for nm, (kinds, fs) in sets.items():
            raw = T[T["kind"].isin(kinds)]
            for f in fs:
                raw = raw[V.FILT[f](raw)]
            raw = raw.assign(wd=raw["sig_date"].dt.weekday)
            S = pd.concat([V.seq(raw[raw["wd"] == w], "E5", kinds != ("M0",)) for w in range(5)])
            rows = []
            for p in list(V.PER) + ["전체"]:
                q = S if p == "전체" else V.per(S, p)
                r = {"기간": p}
                for w in range(5):
                    x = q[q["wd"] == w]["ex_E5"]
                    r[D[w]] = f"{x.mean() * 100:+.2f}% [{len(x)}]"
                a, b = q[q["wd"] == 4], q[q["wd"] != 4]
                (x, tx), (y, ty) = V.ct(a["ex_E5"], a["entry_date"]), V.ct(b["ex_E5"], b["entry_date"])
                r["금-나머지"] = f"{(x - y) * 100:+.2f}%p (t {(x - y) / np.sqrt((x / tx) ** 2 + (y / ty) ** 2):+.1f})"
                r["가장 좋은 요일"] = D[int(q.groupby("wd")["ex_E5"].mean().idxmax())]
                rows.append(r)
            # 순열: 주마다 요일 이름을 무작위로 섞음
            wk = S["sig_date"].dt.to_period("W").astype(str)
            u, inv = np.unique(wk, return_inverse=True)
            x, w = S["ex_E5"].values, S["wd"].values
            def best(w):
                n = np.bincount(w, minlength=5)
                s = np.bincount(w, weights=x, minlength=5)
                k = s / n
                j = k.argmax()
                return k[j] - (s.sum() - s[j]) / (n.sum() - n[j])
            real = best(w)
            sh = []
            for _ in range(1000):
                P = np.argsort(rng.random((len(u), 5)), axis=1)
                sh.append(best(P[inv, w]))
            print(f"\n### {m} · {nm}: 요일별 거래당 지수 초과수익")
            print(pd.DataFrame(rows).to_string(index=False))
            print(f"  '최고 요일' 우위 {real * 100:+.2f}%p, 우연히 이만큼 나올 확률 p={np.mean(np.array(sh) >= real):.2f}")


if __name__ == "__main__":
    main()
