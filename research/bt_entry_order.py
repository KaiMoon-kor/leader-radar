"""추천 매수를 '하루 종일(프리장 포함) 예약 주문'으로 걸어두면 어떨까 (2005~).

같은 신호(현재 규칙 v4, bt2 와 같은 방식으로 주말마다 판정)에 주문 방식만 바꿔 비교한다. 유효기간은 모두 5거래일.
  A 지금 규칙 (스톱 매수)   : 진입가(피벗+0.2%)에 닿으면 매수. 시가가 +3% 넘게 뜨면 포기
  B 예약 지정가 @진입가      : 진입가 이하로 사는 지정가. 시가가 진입가 아래면 시가에 바로 체결 (돌파 확인 전 매수)
  C 예약 지정가 @신호일 종가 : 전날 종가 이하로 사는 지정가 ('종가보다 밑에서 산다')
비중은 모두 계획한 진입가·손절가로 정한 같은 수량 -> R = (청산 - 체결가 - 비용) / (계획 진입가 - 손절가).
청산은 모두 같음: 손절가 / 거래량 실린 50일선 이탈 (bt2 E5).
일봉에는 프리장 가격이 없어 시가를 프리장 체결의 대용으로 쓴다 (실제 프리장은 호가가 얇아 더 불리할 수 있음).
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bt2
from bt2 import COST, MIN_VAL, exit_sim, indicators
from bt_analyze import OUT

PER = [("2005~14", "2005", "2015"), ("2015~24", "2015", "2025"), ("2025~", "2025", "2999"), ("전체", "2005", "2999")]
MODES = ["A 지금 규칙(스톱 매수)", "B 예약 지정가 @진입가", "C 예약 지정가 @전날 종가"]


def fill(a, i, mode, e, c0):
    n = len(a["o"])
    for j in range(i + 1, min(n, i + 6)):
        o, h, l = a["o"][j], a["h"][j], a["l"][j]
        if mode == 0:
            if o > e * 1.03:
                return None
            if o >= e:
                return o, j
            if h >= e:
                return e, j
        else:
            lim = e if mode == 1 else c0
            if o <= lim:
                return o, j
            if l <= lim:
                return lim, j
    return None


def run_stock(args):
    import analysis as A
    sym, mkt, df, rs, regime = args
    x = indicators(df)
    a = {k: x[k].values for k in x.columns}
    dates = x.index
    n = len(x)
    wk = pd.Series(dates.isocalendar().week.values * 10000 + dates.year.values, index=dates)
    is_we = (wk != wk.shift(-1)).values
    out, blocked = [], -1
    for i in range(260, n - 2):
        if not is_we[i] or i <= blocked or not a["tt"][i]:
            continue
        rsp = rs.get(dates[i], np.nan)
        if not (rsp >= 80):
            continue
        sl = slice(i - 129, i + 1)
        base = A.analyze_base_arr(a["h"][sl], a["l"][sl], a["c"][sl], a["v"][sl], a["atrp"][i])
        if base is None or base["state"] not in ("피벗 근접", "형성 중"):
            continue
        dist = a["c"][i] / base["pivot"] - 1
        if dist < -0.03:
            continue
        rr = A.risk_reward(base, None, a["hist"][i])
        e, s = rr["entry"], rr["stop"]
        if s <= 0 or e <= s:
            continue
        # 현재 규칙(v4) 필터 - 신호 시점 정보만 사용
        if A.grade(base) == "C":
            continue
        if mkt == "US":
            if (base["base_high"] - base["base_low"]) / (e - s) < 3 or regime.asof(dates[i]) != 1:
                continue
        elif rr["rr"] < 3 or base["contractions"][-1] > 8:
            continue
        rec = {"market": mkt, "sym": sym, "sig_date": dates[i]}
        last = i + 5
        for m in range(3):
            f = fill(a, i, m, e, a["c"][i])
            if f is None or f[0] <= s * 1.005:
                rec[f"R{m}"], rec[f"stop{m}"] = np.nan, np.nan
                continue
            p, j = f
            xp, k = exit_sim(a, j, p, s, "E5")
            rec[f"R{m}"] = (xp - p - p * COST[mkt]) / (e - s)
            rec[f"stop{m}"] = float(xp <= s * 1.0001)
            rec[f"below{m}"] = float(p < e)
            last = max(last, k)
        out.append(rec)
        blocked = last
    return out


def collect(mkt):
    import bt2_data as B2
    import bt_data as B
    stocks = B2.kr_all() if mkt == "KR" else B2.us_all()
    idx = B.index("^KS11" if mkt == "KR" else "^GSPC")
    c = idx["Close"].astype("float64")
    regime = (c > c.rolling(200).mean()).astype(float)
    close = pd.DataFrame({s: d["Close"].astype("float64") for s, d in stocks.items()})
    vol = pd.DataFrame({s: d["Volume"].astype("float64") for s, d in stocks.items()})
    dv = (close * vol).rolling(20).mean()
    raw = 0.4 * (close / close.shift(63) - 1) + 0.2 * (close / close.shift(126) - 1) + \
        0.2 * (close / close.shift(189) - 1) + 0.2 * (close / close.shift(252) - 1)
    raw = raw.where(dv >= MIN_VAL[mkt])
    cnt = raw.notna().sum(axis=1)
    pct = raw.rank(axis=1, pct=True) * 100
    pct[cnt < 30] = np.nan
    jobs = [(s, mkt, df, pct[s].dropna().to_dict(), regime) for s, df in stocks.items() if pct[s].max() >= 80]
    del close, vol, dv, raw
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        for k, tr in enumerate(ex.map(run_stock, jobs, chunksize=8)):
            rows += tr
            if k % 500 == 0:
                print(mkt, k, "/", len(jobs), len(rows), f"{time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(rows)


def report(t, mkt):
    print(f"\n================ {'미국' if mkt == 'US' else '한국'}  현재 규칙 신호 {len(t)}건 ================")
    print("  (체결률 / 신호당 평균 R (안 사진 건 0) / 체결당 평균 R / 손절 비율 / 진입가 아래 체결 비율 / 합계 R)")
    for pn, lo, hi in PER:
        x = t[(t["sig_date"] >= lo) & (t["sig_date"] < hi)]
        if x.empty:
            continue
        print(f"  {pn}  신호 {len(x)}")
        for m, lab in enumerate(MODES):
            r = x[f"R{m}"]
            f = r.notna()
            print(f"    {lab:22s} 체결 {f.mean():4.0%} | 신호당 {r.fillna(0).mean():+.2f}R | 체결당 {r[f].mean():+.2f}R "
                  f"| 손절 {x.loc[f, f'stop{m}'].mean():4.0%} | 진입가 아래 {x.loc[f, f'below{m}'].mean():4.0%} "
                  f"| 합계 {r.sum():+7.1f}R")


if __name__ == "__main__":
    for mkt in (sys.argv[1:] or ["US", "KR"]):
        p = OUT / f"bt_entry_order_{mkt}.pkl"
        t = pd.read_pickle(p) if p.exists() and "re" not in sys.argv else collect(mkt)
        t.to_pickle(p)
        report(t, mkt)
