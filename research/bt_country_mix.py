"""국가 분산 인덱스 조합 비교 (원화 기준, 연 1회 리밸런싱).

자산 (배당 포함 수정주가, 미국 상장 ETF 는 원/달러 환율로 원화 환산, 환헤지 없음):
  KR  KODEX 200 (069500.KS)      KQ  코스닥 지수 (^KQ11, 배당 미포함)
  US  SPY                          DM  EFA (미국 외 선진국)        EM  EEM (신흥국, 한국 포함)
결과: 연복리 수익률(CAGR), 연 변동성, 최대 낙폭(MDD), 최악의 해, 기간별 CAGR.
"""
import numpy as np
import pandas as pd
import yfinance as yf

from bt_analyze import OUT

TICK = {"KR": "069500.KS", "KQ": "^KQ11", "US": "SPY", "DM": "EFA", "EM": "EEM", "FX": "KRW=X"}
MIX = {
    "한국 100 (코스피200)": {"KR": 1},
    "한국 100 (코스피 80 + 코스닥 20)": {"KR": .8, "KQ": .2},
    "미국 100": {"US": 1},
    "한국 50 / 미국 50": {"KR": .5, "US": .5},
    "한국 30 / 미국 70": {"KR": .3, "US": .7},
    "한국 20 / 미국 50 / 선진 30": {"KR": .2, "US": .5, "DM": .3},
    "한국 20 / 미국 50 / 선진 20 / 신흥 10": {"KR": .2, "US": .5, "DM": .2, "EM": .1},
    "한국 15+코스닥 5 / 미국 50 / 선진 30": {"KR": .15, "KQ": .05, "US": .5, "DM": .3},
    "전세계 시총 근사 (한국 2 / 미국 63 / 선진 25 / 신흥 10)": {"KR": .02, "US": .63, "DM": .25, "EM": .10},
}
PER = [("2007~14", "2004", "2015"), ("2015~24", "2015", "2025"), ("2025~", "2025", "2999"), ("전체", "2004", "2999")]


def prices():
    p = OUT / "bt_country_px.pkl"
    if p.exists():
        return pd.read_pickle(p)
    d = {k: yf.download(t, start="2003-06-01", auto_adjust=True, progress=False, multi_level_index=False)["Close"]
         for k, t in TICK.items()}
    px = pd.DataFrame(d)
    px.to_pickle(p)
    return px


def krw(px):
    px = px.ffill().dropna()
    fx = px.pop("FX")
    for k in ("US", "DM", "EM"):
        px[k] = px[k] * fx                  # 달러 자산 -> 원화
    return px


def run(r, w):
    """연초 리밸런싱 포트폴리오 일별 가치."""
    keys = list(w)
    val, out = 1.0, []
    for _, g in r[keys].groupby(r.index.year):
        grow = (1 + g).cumprod()
        v = (grow * pd.Series(w)).sum(axis=1) * val
        out.append(v)
        val = v.iloc[-1]
    return pd.concat(out)


def stats(v):
    r = v.pct_change().dropna()
    yrs = (v.index[-1] - v.index[0]).days / 365.25
    yearly = v.resample("YE").last().pct_change().dropna()
    return {"CAGR": (v.iloc[-1] / v.iloc[0]) ** (1 / yrs) - 1, "변동성": r.std() * np.sqrt(252),
            "MDD": (v / v.cummax() - 1).min(), "최악의 해": yearly.min() if len(yearly) else np.nan}


def main():
    px = krw(prices())
    px = px[px.index >= "2004-01-01"]
    r = px.pct_change().fillna(0)
    print(f"기간 {px.index[0].date()} ~ {px.index[-1].date()} (원화, 환헤지 없음, 연 1회 리밸런싱)")
    print("\n자산 상관계수 (월간, 원화):")
    print(px.resample("ME").last().pct_change().corr().round(2).to_string())
    rows = []
    for name, w in MIX.items():
        v = run(r, w)
        row = {"조합": name, **stats(v)}
        for pn, lo, hi in PER[:3]:
            x = v[(v.index >= lo) & (v.index < hi)]
            row[pn] = stats(x)["CAGR"] if len(x) > 20 else np.nan
        rows.append(row)
    t = pd.DataFrame(rows).set_index("조합")
    pd.set_option("display.width", 250)
    print("\n" + (t * 100).round(1).to_string())


if __name__ == "__main__":
    main()
