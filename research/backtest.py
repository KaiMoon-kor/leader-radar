"""종목 셋업 백테스트.

매주 마지막 거래일 종가 기준으로 스크리너와 같은 규칙(추세 조건, RS, 베이스/VCP, 손익비)을 적용하고,
다음 5거래일 동안 진입을 시도한 뒤 여러 청산 규칙으로 결과(R 배수)를 기록한다.
진입 방식:  A = 피벗 위 매수 스톱(장중 돌파 즉시)   B = 종가가 피벗 위 + 거래량 1.5배 확인 후 종가 매수
청산 방식:  X1 = 손절 / 1차 목표 전량 / 126일 시간 손절
           X2 = 손절 / 종가 50일선 이탈 시 다음날 시가
           X3 = 1차 목표에서 절반 + 손절 본전 이동, 나머지 50일선 이탈
           X4 = 손절 / +2R 이후 종가 20일선 이탈
비용: 미국 왕복 0.2%, 한국 0.5% (세금·수수료·슬리피지)
주의: 현재 상장 종목만 쓰므로 생존 편향이 있다 → 절대 수익률보다 규칙 간 비교로 해석.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "results" / "backtest"
OUT.mkdir(parents=True, exist_ok=True)
COST = {"US": 0.002, "KR": 0.005}
MAX_HOLD = 500


def indicators(df):
    c = df["Close"].astype("float64")
    h, l, v = df["High"].astype("float64"), df["Low"].astype("float64"), df["Volume"].astype("float64")
    s20, s50, s150, s200 = (c.rolling(n).mean() for n in (20, 50, 150, 200))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atrp = tr.rolling(20).mean() / c
    hi52, lo52 = h.rolling(252).max(), l.rolling(252).min()
    tt = ((c > s150) & (c > s200) & (s150 > s200) & (s200 > s200.shift(22)) & (s50 > s150) & (s50 > s200)
          & (c > s50) & (c >= lo52 * 1.30) & (c >= hi52 * 0.75))
    rs = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
    return pd.DataFrame({"o": df["Open"].astype("float64"), "h": h, "l": l, "c": c, "v": v,
                         "s20": s20, "s50": s50, "atrp": atrp, "tt": tt, "rs": rs,
                         "hist": h.rolling(504, min_periods=252).max(),
                         "vol50": v.rolling(50).mean().shift(1)})


def exits(x, j, p, s, t1, intraday_entry):
    """진입 인덱스 j, 가격 p, 손절 s, 목표 t1 -> {X1..X4: (exit_price, exit_idx, frac-weighted)}."""
    o, h, l, c, s20, s50 = x["o"], x["h"], x["l"], x["c"], x["s20"], x["s50"]
    n = len(c)
    R = p - s
    res = {}
    # X1
    k0 = j if intraday_entry else j + 1
    out = None
    for k in range(k0, min(n, j + 126)):
        if k > j and o[k] <= s: out = (o[k], k); break
        if l[k] <= s: out = (s, k); break
        if k > j and o[k] >= t1: out = (o[k], k); break
        if h[k] >= t1: out = (t1, k); break
    if out is None:
        k = min(n - 1, j + 125); out = (c[k], k)
    res["X1"] = out
    # X2 / X4
    for name in ("X2", "X4"):
        out = None
        armed = False
        for k in range(k0, min(n, j + MAX_HOLD)):
            if k > j and o[k] <= s: out = (o[k], k); break
            if l[k] <= s: out = (s, k); break
            if c[k] >= p + 2 * R: armed = True
            if name == "X2" and k > j and c[k] < s50[k] and k + 1 < n: out = (o[k + 1], k + 1); break
            if name == "X4" and armed and c[k] < s20[k] and k + 1 < n: out = (o[k + 1], k + 1); break
        if out is None:
            k = min(n - 1, j + MAX_HOLD - 1); out = (c[k], k)
        res[name] = out
    # X3: 절반 t1, 나머지 50일선, t1 이후 손절 본전
    half = None; stop = s; out = None
    for k in range(k0, min(n, j + MAX_HOLD)):
        if k > j and o[k] <= stop: out = (o[k], k); break
        if l[k] <= stop: out = (stop, k); break
        if half is None and h[k] >= t1:
            half = max(t1, o[k]) if k > j else t1
            stop = p
        if k > j and c[k] < s50[k] and k + 1 < n: out = (o[k + 1], k + 1); break
    if out is None:
        k = min(n - 1, j + MAX_HOLD - 1); out = (c[k], k)
    res["X3"] = ((half + out[0]) / 2, out[1]) if half is not None else out
    return res


def run_stock(args):
    import analysis as A
    sym, mkt, df, rs_pct, regime = args
    x = indicators(df)
    arr = {k: x[k].values for k in x.columns}
    dates = x.index
    n = len(x)
    week_end = pd.Series(dates.isocalendar().week.values * 10000 + dates.year.values, index=dates)
    is_we = (week_end != week_end.shift(-1)).values
    trades = []
    blocked_until = -1
    for i in range(260, n - 2):
        if not is_we[i] or i <= blocked_until or not arr["tt"][i]:
            continue
        rsp = rs_pct.get(dates[i], np.nan)
        if not (rsp >= 70):
            continue
        sl = slice(i - 129, i + 1)
        base = A.analyze_base_arr(arr["h"][sl], arr["l"][sl], arr["c"][sl], arr["v"][sl], arr["atrp"][i])
        if base is None or base["state"] not in ("피벗 근접", "형성 중"):
            continue
        dist = arr["c"][i] / base["pivot"] - 1
        if dist < -0.05:
            continue
        rr = A.risk_reward(base, None, arr["hist"][i])
        if not (rr["rr"] >= 1.5) or rr["stop"] <= 0:
            continue
        g = A.grade(base)
        reg = regime.asof(dates[i]) if len(regime) else np.nan
        common = {"market": mkt, "sym": sym, "sig_date": dates[i], "grade": g, "rr": rr["rr"], "rs": rsp,
                  "stop_pct": rr["stop_pct"], "base_depth": base["base_depth"], "n_contr": len(base["contractions"]),
                  "last_contr": base["contractions"][-1], "dry_up": base["dry_up"], "dist": dist,
                  "is_vcp": base["is_vcp"], "regime": reg, "new_high": rr["resistance"] is None}
        last_exit = i
        for method in ("A", "B"):
            fill = None
            for j in range(i + 1, min(n, i + 6)):
                o, h, c, v, vol50 = arr["o"][j], arr["h"][j], arr["c"][j], arr["v"][j], arr["vol50"][j]
                e = rr["entry"]
                if method == "A":
                    if o > e * 1.03: break
                    if o >= e: fill = (o, j, True); break
                    if h >= e: fill = (e, j, True); break
                else:
                    if c > e * 1.05: break
                    if c > e and vol50 > 0 and v >= 1.5 * vol50: fill = (c, j, False); break
            if fill is None:
                continue
            p, j, intra = fill
            s = rr["stop"]
            if p <= s * 1.005:
                continue
            ex = exits(arr, j, p, s, rr["target1"], intra)
            row = dict(common, method=method, entry_date=dates[j], entry=p, stop=s, target1=rr["target1"],
                       vol_ratio=arr["v"][j] / arr["vol50"][j] if arr["vol50"][j] > 0 else np.nan)
            cost = COST[mkt]
            for name, (xp, k) in ex.items():
                ret = xp / p - 1 - cost
                row[f"R_{name}"] = ret * p / (p - s)
                row[f"ret_{name}"] = ret
                row[f"days_{name}"] = k - j
                row[f"exit_date_{name}"] = dates[k]
                last_exit = max(last_exit, k)
            trades.append(row)
        if last_exit > i:
            blocked_until = last_exit
    return trades


def rs_panel(stocks):
    rs = {}
    for s, df in stocks.items():
        c = df["Close"].astype("float64")
        rs[s] = 0.4 * (c / c.shift(63) - 1) + 0.2 * (c / c.shift(126) - 1) + 0.2 * (c / c.shift(189) - 1) + 0.2 * (c / c.shift(252) - 1)
    p = pd.DataFrame(rs)
    cnt = p.notna().sum(axis=1)
    pct = p.rank(axis=1, pct=True) * 100
    pct[cnt < 30] = np.nan          # 비교 대상이 30종목 미만인 날은 RS 미산출
    return pct


def regime_series(idx):
    c = idx["Close"].astype("float64")
    return (c > c.rolling(200).mean()).astype(float)


def main():
    import bt_data as B
    markets = sys.argv[1:] or ["US", "KR"]
    all_trades = []
    for mkt in markets:
        t0 = time.time()
        stocks = B.us_stocks() if mkt == "US" else B.kr_stocks()
        idx = B.index("^GSPC" if mkt == "US" else "^KS11")
        reg = regime_series(idx)
        pct = rs_panel(stocks)
        jobs = [(s, mkt, df, pct[s].dropna().to_dict(), reg) for s, df in stocks.items()]
        with ProcessPoolExecutor(max_workers=8) as ex:
            for tr in ex.map(run_stock, jobs, chunksize=4):
                all_trades += tr
        print(mkt, "stocks", len(stocks), "trades so far", len(all_trades), f"{time.time() - t0:.0f}s", flush=True)
    t = pd.DataFrame(all_trades)
    tag = "_".join(markets)
    t.to_pickle(OUT / f"trades_{tag}.pkl")
    t.drop(columns=[c for c in t.columns if c.startswith("exit_date")]).to_csv(
        OUT / f"trades_{tag}.csv", index=False, encoding="utf-8-sig")
    print("saved", len(t))


if __name__ == "__main__":
    main()
