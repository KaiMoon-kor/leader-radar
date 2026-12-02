"""저점매수 추가 검증 (bt_dip.py, bt_dip_alloc.py 후속).

1) 3단계 VIX 재진입 민감도: 1차 VIX 기준(25/30/35), 2차 진정 폭(15/20/30%), 1차 비중(1/4, 1/3, 1/2)
2) 분산위험프리미엄(VRP = VIX - 20일 실현변동성) 과 VIX 기간구조(VIX/VIX3M) 를 1·2차 신호로 바꿨을 때
3) 계좌 단위 비교는 bt_dip_alloc 와 같은 방식 (원화, 지수 1배, 아래 구간 대피 IEF+방어섹터)
"""
import itertools

import numpy as np
import pandas as pd
import yfinance as yf

import bt_portfolio as BP

pd.set_option("display.width", 230)
px = yf.download(["IEF", "XLP", "XLU", "XLV", "KRW=X", "^VIX", "^VIX3M"], start="2004-01-01", auto_adjust=True,
                 progress=False)["Close"].ffill()


def run_weights(above, t1, t2, w1, w2):
    """above: 200일선 위 여부, t1: 1차 조건(bool), t2: 2차 조건(bool, 1차 이후에만 의미)."""
    n = len(above)
    w = np.ones(n)
    s1 = s2 = False
    for i in range(n):
        if above[i]:
            s1 = s2 = False
            continue
        s1 = s1 or bool(t1[i])
        s2 = s2 or (s1 and bool(t2[i]))
        w[i] = w2 if s2 else (w1 if s1 else 0.0)
    return w


def setup(name):
    s, usd, lag = (BP.index_tr("US"), True, 1) if name == "US" else (BP.index_tr("KR"), False, 2)
    cal = s.loc["2005-06-01":].index
    s = s.reindex(cal).ffill()
    fr = px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    k = lambda r: (1 + r) * (1 + fr) - 1
    a = {t: px[t].reindex(cal).ffill().pct_change().fillna(0) for t in ("IEF", "XLP", "XLU", "XLV")}
    shelter = k(0.5 * a["IEF"] + 0.5 * (a["XLP"] + a["XLU"] + a["XLV"]) / 3)
    ir = s.pct_change().fillna(0)
    risk = k(ir) if usd else ir
    above = (s > s.rolling(200, min_periods=150).mean()).shift(1).fillna(False).astype(bool).values
    vix = px["^VIX"].reindex(cal).ffill().shift(lag)
    v3 = px["^VIX3M"].reindex(cal).ffill().shift(lag)
    spx = BP.index_tr("US").reindex(cal).ffill()
    rv = (spx.pct_change().rolling(20).std() * np.sqrt(252) * 100).shift(lag)   # S&P 실현변동성(%)
    return cal, risk, shelter, above, vix, v3, rv


def score(cal, risk, shelter, w):
    w = pd.Series(w, index=cal)
    r = w * risk + (1 - w) * shelter - w.diff().abs().fillna(0) * 0.001
    out = {}
    for pn, lo, hi in BP.PERIODS:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = BP.metrics(e / e.iloc[0])
        out[pn] = (m["CAGR"], m["MDD"], m["샤프"])
    return out


def fmt(o):
    return {k: f"{v[0] * 100:.1f}/{v[1] * 100:.0f}/{v[2]}" for k, v in o.items()}


def main():
    for m in ("US", "KR"):
        cal, risk, shelter, above, vix, v3, rv = setup(m)
        base = score(cal, risk, shelter, above.astype(float))
        print(f"\n=========== {m}  기준(대피만): {fmt(base)}")
        # 1) 민감도
        rows = []
        for th, ease, w1 in itertools.product((25, 30, 35), (0.15, 0.20, 0.30), (0.25, 1 / 3, 0.5)):
            peak = np.zeros(len(cal))
            pk = 0.0
            for i in range(len(cal)):
                pk = 0.0 if above[i] else max(pk, vix.iloc[i] if not np.isnan(vix.iloc[i]) else 0)
                peak[i] = pk
            t1 = (vix >= th).values
            t2 = ((peak >= th) & (vix.values <= (1 - ease) * peak))
            w = run_weights(above, t1, t2, w1, min(1.0, 2 * w1))
            o = score(cal, risk, shelter, w)
            better = sum(o[p][2] > base[p][2] for p in ("2005~2014", "2015~2024", "2025~"))
            rows.append({"1차 VIX": th, "진정 폭": ease, "1차 비중": round(w1, 2), "샤프 개선 구간 수": better,
                         "전체 샤프": o["전체 2005~"][2], "전체 MDD": round(o["전체 2005~"][1], 2),
                         "전체 연수익": round(o["전체 2005~"][0], 3)})
        r = pd.DataFrame(rows)
        print("-- 민감도 (27개 조합)")
        print(r.to_string(index=False))
        print("세 구간 모두 개선된 조합:", int((r["샤프 개선 구간 수"] == 3).sum()), "/ 27")
        # 2) 다른 신호
        vrp = vix - rv
        alts = {
            "VIX≥30 → 진정 20% (기본)": None,
            "VRP≥10 → VRP≥10 이면서 VIX 하락 5일": ((vrp >= 10).values, ((vrp >= 10) & (vix < vix.shift(5))).values),
            "기간구조 역전(VIX>VIX3M) → 정상화(VIX<0.95×VIX3M)": ((vix > v3).values, (vix < 0.95 * v3).values),
            "VIX≥30 → 기간구조 정상화": ((vix >= 30).values, (vix < 0.95 * v3).values),
        }
        for lab, sig in alts.items():
            if sig is None:
                pk = 0.0
                peak = np.zeros(len(cal))
                for i in range(len(cal)):
                    pk = 0.0 if above[i] else max(pk, vix.iloc[i] if not np.isnan(vix.iloc[i]) else 0)
                    peak[i] = pk
                sig = ((vix >= 30).values, (peak >= 30) & (vix.values <= 0.8 * peak))
            w = run_weights(above, sig[0], sig[1], 1 / 3, 2 / 3)
            print(f"{lab:50s}", fmt(score(cal, risk, shelter, w)))


if __name__ == "__main__":
    main()
