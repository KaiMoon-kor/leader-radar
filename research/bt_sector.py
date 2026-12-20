"""'주도주는 주도 섹터에서 나온다' 검증.

현재 규칙(v4) 신호를 신호일의 업종 순위(상위·중간·하위)로 나눠 기대값(평균 R)을 비교한다.
- 업종 순위: screen.py 와 같은 식 (업종 내 RS 평균의 백분위, 종목 3개 이상인 업종만)
- 업종 주도주 수: RS 80+ 종목 수
- 업종 내 1등: 그 종목이 신호일에 자기 업종에서 RS 1위인가
기간: 학습 2005~14 / 검증 2015~24 / 참고 2025~. 청산 E5 (현재 규칙).
주의: 업종 분류는 현재 기준이라 약간의 미래 정보가 섞인다.
"""
import numpy as np
import pandas as pd

import bt_vcp as V
from bt_analyze import OUT
from bt2 import MIN_VAL

PER = [("학습", None, "2015"), ("검증", "2015", "2025"), ("참고", "2025", None), ("전체", None, None)]


def sector_panels(mkt):
    import bt2_data as B2
    import data as D
    stocks = B2.kr_all() if mkt == "KR" else B2.us_all()
    close = pd.DataFrame({s: d["Close"].astype("float64") for s, d in stocks.items()})
    vol = pd.DataFrame({s: d["Volume"].astype("float64") for s, d in stocks.items()})
    liq = (close * vol).rolling(20).mean() >= MIN_VAL[mkt]
    raw = 0.4 * (close / close.shift(63) - 1) + 0.2 * (close / close.shift(126) - 1) + \
        0.2 * (close / close.shift(189) - 1) + 0.2 * (close / close.shift(252) - 1)
    pct = raw.where(liq).rank(axis=1, pct=True) * 100
    sec = D.us_listing().set_index("Symbol")["Industry"] if mkt == "US" else pd.Series(D.kr_sectors())
    sec = sec.reindex(pct.columns).fillna("기타")
    g = pct.T.groupby(sec.values)
    mean, cnt = g.mean().T, g.count().T
    rank = mean.where(cnt >= 3).rank(axis=1, pct=True) * 100
    lead = (pct >= 80).T.groupby(sec.values).sum().T
    top = pct.T.groupby(sec.values).max().T          # 업종 내 최고 RS
    return pct, sec, rank, lead, top


def stat(x):
    r = x["R_E5"]
    if len(r) < 15:
        return f"{len(r):>4}건    -"
    return f"{len(r):>4}건 평균 {r.mean():+.2f}R 승률 {(r > 0).mean():.0%} 잘라낸평균 {r.clip(-1.5, 10).mean():+.2f}R"


def main(broad=False):
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    t["sig_date"] = pd.to_datetime(t["sig_date"])
    rows = []
    for m in ("US", "KR"):
        x = t[t["market"] == m].copy()
        # broad: 손익비·등급 필터 없이 RS 80+ 피벗 근처 신호 전부 (표본 늘리기)
        x = x[(x["rs"] >= 80) & (x["dist"] >= -0.03)].copy() if broad else x[V.current(x, m)].copy()
        pct, sec, rank, lead, top = sector_panels(m)
        def at(df, s, d, col=None):
            c = sec[s] if col is None else col
            return df.at[d, c] if (d in df.index and c in df.columns) else np.nan
        x["sec"] = [sec.get(s, "기타") for s in x["sym"]]
        x["sec_rank"] = [at(rank, s, d) for s, d in zip(x["sym"], x["sig_date"])]
        x["sec_lead"] = [at(lead, s, d) for s, d in zip(x["sym"], x["sig_date"])]
        x["is_top"] = [(at(pct, s, d, s) >= at(top, s, d) - 1e-9) if s in pct.columns else np.nan
                       for s, d in zip(x["sym"], x["sig_date"])]
        x["grp"] = pd.cut(x["sec_rank"], [-1, 33.3, 66.7, 101], labels=["하위", "중간", "상위"])
        x.loc[x["sec"] == "기타", "grp"] = np.nan
        x["lead_g"] = pd.cut(x["sec_lead"], [-1, 1, 3, 1000], labels=["주도주 0~1", "2~3", "4+"])
        rows.append(x)
        print(f"\n================ {m}  현재 규칙 신호 {len(x)}건 (업종 분류 있음 {x['grp'].notna().sum()}) ================")
        for name, col, labs in [("업종 순위", "grp", ["상위", "중간", "하위"]),
                                ("업종 내 주도주 수", "lead_g", ["4+", "2~3", "주도주 0~1"]),
                                ("업종 내 RS 1등", "is_top", [True, False])]:
            print(f"-- {name}")
            for lab in labs:
                y = x[x[col] == lab]
                print(f"  {str(lab):<10}")
                for p, a, b in PER:
                    z = y[(y["entry_date"] >= (a or "1900")) & (y["entry_date"] < (b or "2999"))]
                    print(f"      {p}: {stat(z)}")
        # 조합: 상위 업종 & 1등 vs 하위 업종 단독
        print("-- 조합")
        for lab, msk in [("상위업종·1등", (x["grp"] == "상위") & (x["is_top"] == True)),
                         ("상위업종·1등아님", (x["grp"] == "상위") & (x["is_top"] == False)),
                         ("하위업종·1등(단독)", (x["grp"] == "하위") & (x["is_top"] == True)),
                         ("하위업종·1등아님", (x["grp"] == "하위") & (x["is_top"] == False))]:
            print(f"  {lab:<14}", stat(x[msk]))
    pd.concat(rows).to_pickle(OUT / f"bt_sector{'_broad' if broad else ''}.pkl")


if __name__ == "__main__":
    import sys
    main(broad="broad" in sys.argv)
