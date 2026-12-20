"""영상 검증: '거래대금 상위 100 -> 돈이 몰린 섹터 -> 그 섹터의 오른 종목' 단타가 통하나 (한국, 2010~).

매일 장 마감 후
  - 거래대금(종가×거래량) 상위 100 (삼성전자·SK하이닉스 제외)
  - 그중 '오른 종목'의 거래대금을 섹터별로 합산 -> 1위 섹터
다음 날 시가 매수 -> h 거래일 뒤 종가 매도 (h = 1, 5, 20), 비용 왕복 0.5%.
비교 그룹 (같은 날 같은 방식으로 산 평균)
  G0 전체      : 거래대금 10억 이상 전 종목 (시장 평균)
  G1 상위100↑  : 상위 100 중 오른 종목 전부
  G2 1위섹터↑  : G1 중 1위 섹터 종목            <- 영상 방식 (섹터 선택)
  G3 +저점     : G2 중 60일 저가 대비 +30% 이내 & 52주 고가 대비 -25% 아래 ('저점에서 돈 들어옴')
  G4 +신고가권 : G2 중 52주 고가 대비 -10% 이내 (레이더식 비교용)
섹터: track/kr_sectors.json (현재 분류 28개 업종). 기관 수급은 과거 데이터가 없어 검증 못 함.
한계: 현재 상장 종목만 (상장폐지 제외 -> 결과가 실제보다 좋게 나옴), 현재 업종 분류.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import bt2_data as B2

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "backtest"
EXCL = {"005930", "000660"}
HOLD = [1, 5, 20]
COST = 0.005
PER = [("2010~14", "2010", "2015"), ("2015~19", "2015", "2020"), ("2020~24", "2020", "2025"), ("2025~", "2025", "2999"),
       ("전체", "2010", "2999")]
GROUPS = ["G0 전체", "G1 상위100↑", "G2 1위섹터↑", "G3 +저점", "G4 +신고가권",
          "G2 코스닥만", "G2 코스피만", "G0 코스닥 평균", "G0 코스피 평균"]


def market_map():
    try:
        import data as D
        lst = D.kr_listing()
        return dict(zip(lst["Code"], lst["Market"]))
    except Exception as e:
        print("상장 시장 구분 실패:", e)
        return {}


def panels():
    st = B2.kr_all()
    sec = json.loads((ROOT / "track" / "kr_sectors.json").read_text(encoding="utf-8"))
    syms = [s for s in st if s in sec]
    f = lambda k: pd.DataFrame({s: st[s][k].astype("float64") for s in syms}).sort_index().loc["2009-01-01":]
    o, h, l, c, v = (f(k) for k in ("Open", "High", "Low", "Close", "Volume"))
    return o, h, l, c, v, pd.Series({s: sec[s] for s in syms})


def main():
    o, h, l, c, v, sec = panels()
    mk = market_map()
    val = (c * v).values
    C, O = c.values, o.values
    ret1 = c.pct_change().values
    lo60 = l.rolling(60).min().values
    hi252 = h.rolling(252).max().values
    syms = np.array(c.columns)
    excl = np.isin(syms, list(EXCL))
    secs = sec.reindex(c.columns).values
    dates = c.index
    is_kq = np.array([mk.get(s) == "KOSDAQ" for s in syms])
    rows = []
    for t in range(260, len(dates) - 1):
        vt = np.where(np.isnan(val[t]) | excl, -1, val[t])
        liquid = vt >= 1e9
        top = np.argpartition(-vt, 100)[:100]
        top = top[vt[top] > 0]
        up = top[ret1[t, top] > 0]
        if len(up) == 0:
            continue
        s = pd.Series(vt[up], index=secs[up]).groupby(level=0).sum()
        best = s.idxmax()
        g2 = up[secs[up] == best]
        near_low = (C[t] <= lo60[t] * 1.3) & (C[t] <= hi252[t] * 0.75)
        near_hi = C[t] >= hi252[t] * 0.9
        groups = [np.where(liquid)[0], up, g2, g2[near_low[g2]], g2[near_hi[g2]],
                  g2[is_kq[g2]], g2[~is_kq[g2]], np.where(liquid & is_kq)[0], np.where(liquid & ~is_kq)[0]]
        for hd in HOLD:
            if t + hd >= len(dates):
                continue
            fwd = C[t + hd] / O[t + 1] - 1 - COST
            for gi, g in enumerate(groups):
                r = fwd[g]
                r = r[np.isfinite(r)]
                if len(r):
                    rows.append((dates[t], hd, GROUPS[gi], best, r.mean(), (r > 0).mean(), len(r),
                                 np.mean([mk.get(x) == "KOSDAQ" for x in syms[g]]) if mk else np.nan))
    t = pd.DataFrame(rows, columns=["date", "hold", "group", "sector", "ret", "win", "n", "kosdaq"])
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_pickle(OUT / "turnover_sector.pkl")
    report(t)


def report(t):
    pd.set_option("display.width", 250)
    for hd in HOLD:
        x = t[t["hold"] == hd]
        print(f"\n===== 다음 날 시가 매수 -> {hd}거래일 뒤 종가 매도 (비용 0.5% 차감), 하루 평균 수익률 % =====")
        tab = {}
        for pn, lo, hi in PER:
            y = x[(x["date"] >= lo) & (x["date"] < hi)]
            tab[pn] = y.groupby("group")["ret"].mean() * 100
        tab = pd.DataFrame(tab).reindex(GROUPS)
        base = tab.loc["G0 전체"]
        print(tab.round(2).to_string())
        print("  시장 대비 초과 (G - G0):")
        print((tab - base).drop("G0 전체").round(2).to_string())
        y = x[x["date"] >= "2010"]
        w = y.groupby("group").agg(승률=("win", "mean"), 하루평균종목수=("n", "mean"), 일수=("ret", "size"),
                                   코스닥비중=("kosdaq", "mean")).reindex(GROUPS)
        print((w.assign(승률=w["승률"] * 100, 코스닥비중=w["코스닥비중"] * 100)).round(1).to_string())
    x = t[(t["hold"] == 5) & (t["group"] == "G2 1위섹터↑")]
    print("\n1위 섹터로 가장 자주 뽑힌 업종:", x["sector"].value_counts().head(8).to_dict())


if __name__ == "__main__":
    import sys
    p = OUT / "turnover_sector.pkl"
    report(pd.read_pickle(p)) if p.exists() and "re" not in sys.argv else main()
