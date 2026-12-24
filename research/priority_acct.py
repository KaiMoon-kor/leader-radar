"""우선순위 연구 2: 후보를 줄이는 방법의 계좌 효과. python research/priority_acct.py  (priority.py 먼저)

  업종당 1개: 같은 업종을 이미 들고 있으면 새 신호를 건너뜀 (업종 분류 없는 종목은 그대로 매수)
  최대 N개 : 동시에 N개까지만 보유, 꽉 차면 건너뜀. 같은 날은 순서(rs / 차분함 / 무작위) 대로
칸 = 연수익 (최대낙폭) 샤프 · 거래당 평균R [거래 수]
"""
import numpy as np
import pandas as pd

import bt3
import bt3_data as B3

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 20)
PER = {"US": [("1985~04", "1985", "2004"), ("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2100")],
       "KR": [("1991~04", "1991", "2004"), ("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2100")]}


def pick(t, order=None, sec=False, cap=None, seed=None):
    if seed is not None:
        t = t.assign(_o=np.random.default_rng(seed).random(len(t)))
        order = "_o"
    t = t.sort_values(["entry_date", order or "rs"], ascending=[True, False])
    open_, keep = [], []
    for r in t.itertuples():
        open_ = [o for o in open_ if o[0] > r.entry_date]
        if cap and len(open_) >= cap:
            continue
        if sec and isinstance(r.secname, str) and any(o[1] == r.secname for o in open_):
            continue
        open_.append((r.exit_date, r.secname))
        keep.append(r.Index)
    return t.loc[keep]


def main():
    for m in ("US", "KR"):
        f = pd.read_pickle(bt3.OUT / f"priority_{m}.pkl")
        t = f[f["rule"]]
        px = B3.us_full() if m == "US" else B3.kr_full()
        px = {s: px[s] for s in t["sym"].unique() if s in px}
        ic = bt3._index_close(m)
        ev = pd.concat([pd.Series(1, index=t["entry_date"]), pd.Series(-1, index=t["exit_date"])]).sort_index().cumsum()
        ev = ev[ev.index >= "2005"]
        print(f"\n### {m}: 신호를 다 샀다면 동시 보유 중앙값 {ev.median():.0f}, 90% {ev.quantile(.9):.0f}, 최대 {ev.max()}")
        var = {"현재 (전부, RS 순)": pick(t), "업종당 1개": pick(t, sec=True), "최대 8개": pick(t, cap=8), "최대 5개": pick(t, cap=5),
               "업종당 1개+최대 8개": pick(t, sec=True, cap=8), "차분한 순+업종당 1개+최대 8개": pick(t, "calm", True, 8)}
        rows = []
        for nm, x in var.items():
            eq = bt3.portfolio(m, x, px, ic)
            r = {"방법": nm}
            for pn, lo, hi in PER[m]:
                e = eq.loc[lo:f"{hi}-12-31"]
                s = x[(x["entry_date"] >= lo) & (x["entry_date"] <= f"{hi}-12-31")]["R_E5"]
                k = bt3.metrics(e)
                r[pn] = f"{k['연수익%']:.1f}% ({k['MDD%']:.0f}%) {k['샤프']:.2f} · {s.mean():+.2f}R [{len(s)}]"
            rows.append(r)
        print(pd.DataFrame(rows).to_string(index=False))
        # 순서의 값어치: 최대 5개에서 무작위 순서 40번과 비교 (2005~)
        def sh(x):
            return bt3.metrics(bt3.portfolio(m, x, px, ic).loc["2005":])["샤프"]
        rnd = [sh(pick(t, cap=5, seed=s)) for s in range(40)]
        print("최대 5개, 2005~ 샤프: 무작위 40번", f"{np.mean(rnd):.2f} ({min(rnd):.2f}~{max(rnd):.2f})",
              "|", ", ".join(f"{o} {sh(pick(t, o, cap=5)):.2f}" for o in ("rs", "calm", "tight", "rsl_p", "resil", "quiet")))


if __name__ == "__main__":
    main()
