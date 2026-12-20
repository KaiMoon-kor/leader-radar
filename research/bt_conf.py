"""신뢰도 점수 중 과거 재현 가능한 두 항목(업종 강도 30, 시장 환경 20)이 수익을 가르는지 검증.

실적(30)·개미 심리(20)는 과거 시점 데이터가 없어 제외. 업종 분류는 현재 기준(약간의 미래 정보).
입력: bt2.py 결과. 현재 규칙(v4) 거래만, 청산 E5.
"""
import numpy as np
import pandas as pd

import bt_vcp as V
from bt_analyze import OUT
from bt2 import MIN_VAL

P = [("학습", "2005", "2015"), ("검증", "2015", "2025"), ("참고", "2025", "2100")]
IDX = {"US": ["^GSPC", "^IXIC", "^RUT"], "KR": ["^KS11", "^KQ11"]}


def scores(mkt):
    import bt2_data as B2
    import bt_data as B
    import data as D
    stocks = B2.kr_all() if mkt == "KR" else B2.us_all()
    close = pd.DataFrame({s: d["Close"].astype("float64") for s, d in stocks.items()})
    vol = pd.DataFrame({s: d["Volume"].astype("float64") for s, d in stocks.items()})
    liq = (close * vol).rolling(20).mean() >= MIN_VAL[mkt]
    raw = 0.4 * (close / close.shift(63) - 1) + 0.2 * (close / close.shift(126) - 1) + \
        0.2 * (close / close.shift(189) - 1) + 0.2 * (close / close.shift(252) - 1)
    pct = raw.where(liq).rank(axis=1, pct=True) * 100
    # 업종 강도 (screen.py 와 같은 식)
    if mkt == "US":
        sec = D.us_listing().set_index("Symbol")["Industry"]
    else:
        sec = pd.Series(D.kr_sectors())
    sec = sec.reindex(pct.columns).fillna("기타")
    g = pct.T.groupby(sec.values)
    mean, cnt = g.mean().T, g.count().T
    rank = mean.where(cnt >= 3).rank(axis=1, pct=True) * 100
    lead = (pct >= 80).T.groupby(sec.values).sum().T
    sc_sec = 21 * rank.fillna(0) / 100 + 9 * (lead / 5).clip(upper=1)
    # 시장 환경 (screen.regime 와 같은 식, 20점 만점)
    ups, n = 0, 0
    for s in IDX[mkt]:
        c = B.index(s)["Close"].astype("float64").reindex(close.index).ffill()
        ups = ups + (c > c.rolling(50).mean()).astype(int) + (c > c.rolling(200).mean()).astype(int)
        n += 2
    above = (close > close.rolling(50).mean()) & liq & close.shift(251).notna()
    breadth = above.sum(axis=1) / (liq & close.shift(251).notna()).sum(axis=1).clip(lower=1)
    sc_mkt = 20 * (0.6 * ups / n + 0.4 * (breadth / 0.6).clip(upper=1))
    return sc_sec, sec, sc_mkt


def main():
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    t["sig_date"] = pd.to_datetime(t["sig_date"])
    for m in ("US", "KR"):
        x = t[t["market"] == m].copy()
        x = x[V.current(x, m)]
        sc_sec, sec, sc_mkt = scores(m)
        x["sc_sector"] = [sc_sec.at[d, sec[s]] if sec[s] in sc_sec.columns and d in sc_sec.index else np.nan
                          for s, d in zip(x["sym"], x["sig_date"])]
        x["sc_market"] = sc_mkt.reindex(x["sig_date"]).values
        x["sc_both"] = x["sc_sector"] + x["sc_market"]
        print(f"\n===== {m} 현재 규칙 거래 {len(x)} =====")
        for col, edges in [("sc_sector", [0, 15, 22, 26, 31]), ("sc_market", [0, 8, 14, 18, 21]),
                           ("sc_both", [0, 30, 38, 44, 51])]:
            print(f"-- {col}")
            for lo, hi in zip(edges, edges[1:]):
                msk = (x[col] >= lo) & (x[col] < hi)
                r = [f"  {lo:>2}~{hi:<3}"]
                for p, a, b in P:
                    y = x[msk & (x["entry_date"] >= a) & (x["entry_date"] < b)]["R_E5"]
                    r.append(f"{len(y):4d} {y.mean():+.2f}±{(y.std() / np.sqrt(len(y)) if len(y) > 1 else 0):.2f}"
                             if len(y) else "   0")
                print(" | ".join(r))
            y = x[[col, "R_E5"]].dropna()
            print(f"  순위상관(전체) {y[col].rank().corr(y['R_E5'].rank()):+.3f}")
        x.to_pickle(OUT / f"bt_conf_{m}.pkl")


if __name__ == "__main__":
    main()
