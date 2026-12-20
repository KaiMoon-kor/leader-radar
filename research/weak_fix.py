"""약한 구간 보완 후보 계좌 검증. python research/weak_fix.py

후보 (weak_periods.py에서 방향이 세 구간 이상 일관이었던 것 + 사이트 기본 표시 필터 점검):
  Q  거래량 조용(최근 5일 거래량 < 50일 평균). 사이트가 두 시장 모두 기본으로 거르고 있음 -> 시장별로 맞는지
  S  손절폭 5% 미만 제외 (미국 네 구간 중 세 구간 나쁨)
칸 = 연수익% (최대낙폭%) 샤프, 1% 리스크 계좌 (bt3.portfolio)
"""
import pandas as pd

import bt3
import bt3_data as B3
from weak_periods import PER

pd.set_option("display.width", 260)


def main():
    for m in ("US", "KR"):
        _, t = bt3.v5(m)
        prices = B3.us_full() if m == "US" else B3.kr_full()
        ic = bt3._index_close(m)
        var = {"현재 규칙": t, "Q 거래량 조용만": t[t["vr5"] < 1], "S 손절폭 5% 미만 제외": t[t["stop_pct"] >= 0.05],
               "Q+S": t[(t["vr5"] < 1) & (t["stop_pct"] >= 0.05)]}
        rows = []
        for nm, x in var.items():
            eq = bt3.portfolio(m, x, prices, ic)
            r = {"규칙": nm, "거래": len(x)}
            for pn, lo, hi in PER[m]:
                e = eq.loc[lo:f"{hi}-12-31"]
                if len(e) > 50:
                    mm = bt3.metrics(e)
                    s = x[(x["entry_date"] >= lo) & (x["entry_date"] <= f"{hi}-12-31")]["R_E5"]
                    r[pn] = f"{mm['연수익%']:.1f}% ({mm['MDD%']:.0f}%) {mm['샤프']:.2f} · {s.mean():+.2f}R"
            rows.append(r)
        print(f"\n### {m}: 계좌 (1% 리스크)  칸 = 연수익 (MDD) 샤프 · 거래당 평균R")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
