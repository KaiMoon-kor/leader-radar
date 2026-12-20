"""재검증 백테스트: 넓은 유니버스(bt2_data) + 손익비 필터 변형.

기존 backtest.py 와 다른 점
- 유니버스: 현재 상장 전 종목 (S&P500/대형주 선별 편향 제거). 신호 시점 거래대금 필터(실전과 같음), RS도 그날 유동성 통과 종목끼리 순위.
- 손익비 사전 필터(1.5) 제거 -> 손익비 낮은 셋업도 모두 기록.
- 손익비 두 가지: rr_cap (현재: 1차 목표를 2년 고점에서 자름), rr_unc (자르지 않은 측정 이동).
- 청산: E1 종가 50일선 이탈 / E5 거래량 실린 50일선 이탈 (현재 실전). 손절은 공통.
구간: 2005~2014 학습 / 2015~2024 검증 / 2025~ (이미 재현 검증으로 본 구간, 참고용)
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from backtest import COST, indicators
from bt_analyze import OUT

MIN_VAL = {"US": 20e6, "KR": 50e8}


def exit_sim(a, j, p, s, rule):
    o, h, l, c, s50, v, v50 = a["o"], a["h"], a["l"], a["c"], a["s50"], a["v"], a["vol50"]
    n = len(c)
    for k in range(j, min(n, j + 500)):
        if k > j and o[k] <= s: return o[k], k
        if l[k] <= s: return s, k
        if k > j and k + 1 < n and c[k] < s50[k] and (rule == "E1" or v[k] >= v50[k]):
            return o[k + 1], k + 1
    k = min(n - 1, j + 499)
    return c[k], k


def select_feats(a, i, idxc):
    """후보 중 고르기용 지표 (bt_select.py). 모두 신호일 i 종가까지의 정보만 사용."""
    c, h, v = a["c"], a["h"], a["v"]
    lr = np.diff(np.log(c[i - 252:i + 1]))                 # 최근 252일 일간 로그수익
    f = {"hi52p": c[i] / h[i - 251:i + 1].max(),             # George-Hwang 52주 고가 근접도
         "max21": float(np.max(np.exp(lr[-21:]) - 1)),       # Bali 등 MAX (최근 한 달 최대 일간 상승)
         "atrp": a["atrp"][i],                               # 변동성 (ADR 비슷)
         "ret21": c[i] / c[i - 21] - 1,                      # 단기 반전
         "vol_yr": v[i - 49:i + 1].mean() / max(v[i - 251:i + 1].mean(), 1e-9)}  # Lee-Swaminathan 거래량
    form = lr[:-21]                                          # 12-1개월 형성 구간
    ret = np.exp(form.sum()) - 1
    f["fip"] = float(np.sign(ret) * ((form < 0).mean() - (form > 0).mean()))   # Da 등 정보 불연속성 (작을수록 꾸준)
    y = np.log(c[i - 125:i + 1])
    t = np.arange(126)
    f["r2_126"] = float(np.corrcoef(t, y)[0, 1] ** 2)       # 추세 매끄러움 (Clenow)
    ic = idxc[i - 252:i + 1] if idxc is not None else None
    if ic is not None and np.isfinite(ic).all():
        m = np.diff(np.log(ic))
        b = np.cov(lr, m)[0, 1] / np.var(m, ddof=1)
        res = lr - lr.mean() - b * (m - m.mean())
        f["resid_mom"] = float(res[:-21].sum() / (res[:-21].std() * np.sqrt(len(res) - 21)))  # Blitz 잔차 모멘텀
        rl = c[i - 251:i + 1] / idxc[i - 251:i + 1]
        f["rsl_p"] = float(rl[-1] / rl.max())                # RS선 52주 고점 근접 (1 = RS선 신고가)
    return f


def run_stock(args):
    import analysis as A
    sym, mkt, df, rs, regime, idx_close = args
    x = indicators(df)
    a = {k: x[k].values for k in x.columns}
    dates = x.index
    idxc = idx_close.reindex(dates).ffill().values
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
        fill = None
        for j in range(i + 1, min(n, i + 6)):
            if a["o"][j] > e * 1.03: break
            if a["o"][j] >= e: fill = (a["o"][j], j); break
            if a["h"][j] >= e: fill = (e, j); break
        if fill is None:
            continue
        p, j = fill
        if p <= s * 1.005:
            continue
        b2 = A.analyze_base_arr(a["h"][sl], a["l"][sl], a["c"][sl], a["v"][sl], a["atrp"][i] * 2)  # 큰 파동만 (문턱 2배)
        vv, cc = a["v"][i - 49:i + 1], a["c"][i - 50:i + 1]
        up = np.diff(cc) > 0
        vol_f = {f"vr{k}": vv[-k:].mean() / vv.mean() if vv.mean() > 0 else np.nan for k in (3, 5, 10, 20)}
        vol_f["ud50"] = vv[up].sum() / vv[~up].sum() if vv[~up].sum() > 0 else np.nan     # 상승일/하락일 거래량
        cc20, vv20 = cc[-21:], vv[-20:]
        up20 = np.diff(cc20) > 0
        vol_f["ud20"] = vv20[up20].sum() / vv20[~up20].sum() if vv20[~up20].sum() > 0 else np.nan
        vol_f["vmin10"] = vv[-10:].min() / vv.mean() if vv.mean() > 0 else np.nan          # 최근 10일 최저 거래량
        # 후보 유지 기간: 추세 조건 + RS 80 을 연속으로 만족한 거래일 수, 최근 60일 중 만족 일수
        k0 = i
        while k0 - 1 >= 0 and a["tt"][k0 - 1] and rs.get(dates[k0 - 1], 0) >= 80:
            k0 -= 1
        vol_f["streak"] = i - k0 + 1
        vol_f["in60"] = sum(1 for k in range(i - 59, i + 1) if a["tt"][k] and rs.get(dates[k], 0) >= 80)
        vol_f.update(select_feats(a, i, idxc))
        rec = {**vol_f, "contr2": tuple(b2["contractions"]) if b2 else (), "market": mkt, "sym": sym, "sig_date": dates[i], "entry_date": dates[j], "grade": A.grade(base),
               "rs": rsp, "dist": dist, "last_contr": base["contractions"][-1], "stop_pct": rr["stop_pct"],
               "rr_cap": rr["rr"], "rr_unc": (base["base_high"] - base["base_low"]) / (e - s),
               "capped": rr["resistance"] is not None, "regime": regime.asof(dates[i]),
               "entry_px": p, "stop": s,
               # bt_vcp.py 용 베이스 세부값
               "contr": tuple(base["contractions"]), "tight": base["tightening"], "is_vcp": base["is_vcp"],
               "base_len": base["base_len"], "depth": base["base_depth"], "dry_up": base["dry_up"],
               "bo_vol": a["v"][j] / a["vol50"][j] if a["vol50"][j] > 0 else np.nan}  # vol50 은 전일까지 평균
        last = j
        for rule in ("E1", "E5"):
            xp, k = exit_sim(a, j, p, s, rule)
            ret = xp / p - 1 - COST[mkt]
            rec[f"R_{rule}"] = ret * p / (p - s)
            rec[f"days_{rule}"] = k - j
            if rule == "E5":
                last = k
                rec["exit_date"] = dates[k]
                rec["exit_px"] = xp
        out.append(rec)
        blocked = last
    return out


def main():
    import bt2_data as B2
    import bt_data as B
    markets = sys.argv[1:] or ["KR", "US"]
    rows = []
    for mkt in markets:
        t0 = time.time()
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
        del close, vol, dv, raw
        jobs = [(s, mkt, df, pct[s].dropna().to_dict(), regime, c) for s, df in stocks.items()
                if pct[s].max() >= 80]
        print(mkt, "종목", len(stocks), "RS80 경험", len(jobs), flush=True)
        with ProcessPoolExecutor(max_workers=8) as ex:
            for k, tr in enumerate(ex.map(run_stock, jobs, chunksize=8)):
                rows += tr
                if k % 500 == 0:
                    print(mkt, k, len(rows), f"{time.time() - t0:.0f}s", flush=True)
    t = pd.DataFrame(rows)
    t.to_pickle(OUT / f"bt2_trades_{'_'.join(markets)}.pkl")
    print("저장", len(t))


if __name__ == "__main__":
    main()
