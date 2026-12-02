"""지수 저점매수 이벤트 연구: 공포·과매도·옵션만기·시장 폭 조건별 기대값과 위험.

신호: 그날 종가까지의 정보로 판정 -> 다음 날 종가에 매수 (미래 정보 없음).
측정: 20/60/120거래일 뒤 수익, 매수 후 60일 안 최대 하락(MAE), MAE ≤ -10% 확률.
같은 조건이 연달아 뜨면 첫날만 (이후 20거래일 무시) -> 사실상 독립 사건 수.
기준선: 아무 날이나 샀을 때 (같은 방식).
구간: 1990~2004 / 2005~2014 / 2015~ (지수별 데이터 시작이 다름).
한계: 지수는 가격지수(배당 제외, 모든 조건에 같은 영향). 풋콜비율·개인 심리 설문은 무료 과거 자료가 없어 제외.
"""
import numpy as np
import pandas as pd
import yfinance as yf

PER = [("1990~2004", "1990", "2005"), ("2005~2014", "2005", "2015"), ("2015~", "2015", "2100")]


def load():
    sym = ["^GSPC", "^IXIC", "^KS11", "^VIX", "^VIX3M"]
    d = yf.download(sym, start="1985-01-01", auto_adjust=False, progress=False, group_by="ticker")
    return d


def rsi(c, n=14):
    dlt = c.diff()
    up, dn = dlt.clip(lower=0).ewm(alpha=1 / n).mean(), (-dlt.clip(upper=0)).ewm(alpha=1 / n).mean()
    return 100 - 100 / (1 + up / dn)


def opex_days(idx):
    """매월 셋째 금요일(휴장이면 그 전 거래일)."""
    s = pd.Series(idx, index=idx)
    out = []
    for (y, m), g in s.groupby([idx.year, idx.month]):
        fr = pd.date_range(f"{y}-{m:02d}-01", periods=31, freq="D")
        fr = fr[(fr.month == m) & (fr.weekday == 4)]
        if len(fr) >= 3:
            t = fr[2]
            k = g[g <= t]
            if len(k):
                out.append(k.iloc[-1])
    return pd.DatetimeIndex(out)


def breadth_us():
    """미국 유동성 종목 중 50일선 위 비율 (2005~, bt2 유니버스)."""
    import bt2_data as B2
    st = B2.us_all()
    close = pd.DataFrame({s: d["Close"].astype("float64") for s, d in st.items()})
    vol = pd.DataFrame({s: d["Volume"].astype("float64") for s, d in st.items()})
    liq = (close * vol).rolling(20).mean() >= 20e6
    above = (close > close.rolling(50).mean()) & liq
    return above.sum(axis=1) / liq.sum(axis=1).clip(lower=1)


def signals(c, v, vol, vix, vix3, br):
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    dd = c / c.rolling(252, min_periods=120).max() - 1
    r = rsi(c)
    vp = vix.rolling(20).max()
    vpct = vix.rolling(252, min_periods=120).rank(pct=True)
    down = c < c.shift()
    cap = down & (vol > 2 * vol.rolling(50).mean())          # 투매형 거래량 (팔 사람이 한꺼번에)
    ox = pd.Series(False, index=c.index)
    ox[ox.index.isin(opex_days(c.index))] = True
    S = {
        "조정 -10%": dd <= -0.10,
        "약세장 -20%": dd <= -0.20,
        "이격도(50일) 92 이하": c / s50 <= 0.92,
        "RSI14 < 30": r < 30,
        "VIX ≥ 30": vix >= 30,
        "VIX ≥ 40": vix >= 40,
        "VIX 1년 최고 5%": vpct >= 0.95,
        "VIX 정점 후 -20% (공포 진정)": (vp >= 30) & (vix <= 0.8 * vp),
        "VIX > VIX3M (공포 역전)": vix > vix3,
        "투매 거래량(하락일 2배)": cap,
        "옵션만기일 & 조정 -5%": ox & (dd <= -0.05),
        "시장 폭 15% 이하": br <= 0.15,
        "시장 폭 15%↓ 뒤 30% 회복": (br.rolling(20).min() <= 0.15) & (br >= 0.30),
    }
    base = {"조정 -10%": dd <= -0.10, "RSI14 < 30": r < 30, "VIX 1년 최고 5%": vpct >= 0.95,
            "투매": cap, "폭 15%↓": br <= 0.15}
    cnt = sum(x.fillna(False).astype(int) for x in base.values())
    S["복합 2개 이상"] = cnt >= 2
    S["복합 3개 이상"] = cnt >= 3
    S["200일선 위 + 조정 -10%"] = (c > s200) & (dd <= -0.10)
    S["200일선 아래 + 조정 -10%"] = (c <= s200) & (dd <= -0.10)
    return {k: x.fillna(False) for k, x in S.items()}, dd


def events(sig, gap=20):
    out, last = [], -10 ** 9
    for i in np.where(sig.values)[0]:
        if i - last > gap:
            out.append(i)
            last = i
    return out


def measure(c, idx_list, n_max):
    cv = c.values
    rows = []
    for i in idx_list:
        j = i + 1
        if j + 120 >= n_max:
            continue
        e = cv[j]
        rows.append({"d": c.index[i], "r20": cv[j + 20] / e - 1, "r60": cv[j + 60] / e - 1, "r120": cv[j + 120] / e - 1,
                     "mae60": cv[j:j + 61].min() / e - 1})
    return pd.DataFrame(rows)


def summarize(df):
    if df.empty:
        return {}
    return {"n": len(df), "20일": df.r20.mean(), "60일": df.r60.mean(), "120일": df.r120.mean(),
            "120일 승률": (df.r120 > 0).mean(), "60일 내 최대하락": df.mae60.mean(), "추가 -10% 확률": (df.mae60 <= -0.10).mean()}


def main():
    raw = load()
    vix = raw["^VIX"]["Close"]
    vix3 = raw["^VIX3M"]["Close"]
    br = breadth_us()
    pd.set_option("display.width", 250)
    for name, sym in [("S&P500", "^GSPC"), ("나스닥", "^IXIC"), ("코스피", "^KS11")]:
        d = raw[sym].dropna(subset=["Close"])
        c, vol = d["Close"], d["Volume"].astype(float)
        lag = 1 if sym != "^KS11" else 2               # 코스피는 장 마감 때 그날 미국 VIX 를 모름
        vv = vix.reindex(c.index).ffill().shift(lag - 1)
        v3 = vix3.reindex(c.index).ffill().shift(lag - 1)
        b = br.reindex(c.index).ffill().shift(lag - 1) if sym != "^KS11" else br.reindex(c.index).ffill().shift(1)
        if sym == "^KS11":                              # 한국 거래량은 지수에 의미가 약해 투매 조건 대신 자체 폭 없음
            pass
        S, dd = signals(c, None, vol, vv, v3, b)
        n = len(c)
        rows = []
        for pname, a, z in PER:
            msk = (c.index >= a) & (c.index < z)
            if msk.sum() < 300:
                continue
            allidx = [i for i in range(n) if msk[i]][::5]          # 기준선: 5일마다 표본
            rows.append({"조건": "기준선(아무 날)", "구간": pname, **summarize(measure(c, allidx, n))})
            for k, s in S.items():
                ev = [i for i in events(s) if msk[i]]
                rows.append({"조건": k, "구간": pname, **summarize(measure(c, ev, n))})
        o = pd.DataFrame(rows)
        o.to_csv(f"results/backtest/dip_{sym.strip('^')}.csv", index=False, encoding="utf-8-sig")
        print(f"\n================ {name}")
        for col in ["n", "120일", "추가 -10% 확률"]:
            t = o.pivot(index="조건", columns="구간", values=col)
            t = t.reindex([x for x in o["조건"].unique()])
            print(f"-- {col}")
            print((t if col == "n" else t.round(3)).to_string())


if __name__ == "__main__":
    main()
