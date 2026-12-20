"""영상 검증 2: 기관 수급 ('기관 누적 순매수가 고개를 드는 종목') - 나무증권 API, 2022-11~.

데이터: 나무증권 /krstock/quote/v1/currentInvestor (종목별 일별 투자자 순매수 수량, 최대 999일)
  autotrade 의 조회 전용 Client 를 쓴다 (키는 autotrade/secrets 에만 있음). 캐시 data/bt/kr_investor.pkl
순매수 금액 = 순매수 수량 × 그날 종가.
신호 (장 마감 후 판단 -> 다음 날 시가 매수 -> h 거래일 뒤 종가 매도, 비용 왕복 0.5%)
  G0 전체          : 거래대금 10억 이상 전 종목
  I1 기관 5일 매수  : 기관 5일 순매수 / 5일 거래대금 상위 10%
  I2 고개 듦(영상)  : 기관 120일 누적 > 0 (오래 매집) & 5일 순매수 상위 10% & 전 20일은 순매도~보합
  I3 외국인 5일 매수: 비교용
  V2 영상 전체     : 거래대금 상위 100 1위 섹터 상승 종목 중 기관 5일 순매수 > 0
  V0 영상(수급 X)  : 거래대금 상위 100 1위 섹터 상승 종목 (bt_turnover_sector G2 와 같음)
한계: 2022-11~ 약 4년(상승장 2025~ 비중 큼), 현재 상장 종목만, 현재 업종 분류.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import bt2_data as B2
from bt_data import BT

ROOT = Path(__file__).resolve().parent.parent
CACHE = BT / "kr_investor.pkl"
HOLD = [1, 5, 20]
COST = 0.005
EXCL = {"005930", "000660"}
PER = [("2023", "2023", "2024"), ("2024", "2024", "2025"), ("2025~", "2025", "2999"), ("전체", "2023", "2999")]
GROUPS = ["G0 전체", "I1 기관 5일 매수 상위10%", "I2 기관 고개 듦(영상)", "I3 외국인 5일 매수 상위10%",
          "V0 영상 섹터(수급X)", "V2 영상 섹터+기관매수"]


def collect(syms):
    sys.path.insert(0, r"C:\Users\zxcvb\autotrade")
    from autotrade.namuh import Client
    c = Client("live")
    out = pd.read_pickle(CACHE) if CACHE.exists() else {}
    today = pd.Timestamp.today().strftime("%Y%m%d")
    t0 = time.time()
    for k, s in enumerate(syms):
        if s in out:
            continue
        try:
            j = c.call("/krstock/quote/v1/currentInvestor", dict(market_cd="KRX", iem_cd=s, array_cnt="999"))
            o = [r for r in (j.get("Output_0") or []) if r.get("bsop_date1") and r["bsop_date1"] < today]
            df = pd.DataFrame({"date": pd.to_datetime([r["bsop_date1"] for r in o]),
                               "close": [float(r["stck_prpr"]) for r in o],
                               "inst": [float(r["gigwan"]) for r in o],
                               "frgn": [float(r["invest"]) for r in o],
                               "person": [float(r["person"]) for r in o]}).set_index("date").sort_index()
            out[s] = df
        except Exception as e:
            print("실패", s, e)
        if k % 200 == 0:
            pd.to_pickle(out, CACHE)
            print(k, "/", len(syms), f"{time.time() - t0:.0f}s", flush=True)
    pd.to_pickle(out, CACHE)
    return out


def main():
    st = B2.kr_all()
    sec = json.loads((ROOT / "track" / "kr_sectors.json").read_text(encoding="utf-8"))
    syms = sorted(s for s in st if s in sec)
    inv = collect(syms) if ("re" in sys.argv or not CACHE.exists() or "fetch" in sys.argv) else pd.read_pickle(CACHE)
    syms = [s for s in syms if s in inv and len(inv[s]) > 150]
    f = lambda k: pd.DataFrame({s: st[s][k].astype("float64") for s in syms}).sort_index().loc["2022-06-01":]
    o, c, v = f("Open"), f("Close"), f("Volume")
    idx = c.index
    g = lambda k: pd.DataFrame({s: inv[s][k] * inv[s]["close"] for s in syms}).reindex(idx)
    inst, frgn = g("inst"), g("frgn")
    val = c * v
    tv5 = val.rolling(5).sum()
    i5 = inst.rolling(5).sum() / tv5
    i20p = inst.shift(5).rolling(20).sum() / val.shift(5).rolling(20).sum()
    i120 = inst.rolling(120).sum()
    f5 = frgn.rolling(5).sum() / tv5
    secs = pd.Series(sec).reindex(c.columns).values
    excl = np.isin(np.array(c.columns), list(EXCL))
    C, O, V = c.values, o.values, val.values
    R1 = c.pct_change().values
    I5, I20P, I120, F5 = i5.values, i20p.values, i120.values, f5.values
    rows = []
    start = idx.searchsorted(pd.Timestamp("2023-01-02"))
    for t in range(start, len(idx) - 1):
        liquid = np.nan_to_num(V[t]) >= 1e9
        ok = liquid & np.isfinite(I5[t])
        if ok.sum() < 200:
            continue
        q_i = np.nanquantile(I5[t][ok], 0.9)
        q_f = np.nanquantile(F5[t][ok & np.isfinite(F5[t])], 0.9)
        i1 = np.where(ok & (I5[t] >= q_i))[0]
        i2 = np.where(ok & (I5[t] >= q_i) & (I120[t] > 0) & (I20P[t] <= 0.005))[0]
        i3 = np.where(ok & (F5[t] >= q_f))[0]
        vt = np.where(np.isnan(V[t]) | excl, -1, V[t])
        top = np.argpartition(-vt, 100)[:100]
        up = top[(vt[top] > 0) & (R1[t, top] > 0)]
        v0 = v2 = np.array([], int)
        if len(up):
            best = pd.Series(vt[up], index=secs[up]).groupby(level=0).sum().idxmax()
            v0 = up[secs[up] == best]
            v2 = v0[np.nan_to_num(I5[t][v0]) > 0]
        groups = [np.where(liquid)[0], i1, i2, i3, v0, v2]
        for hd in HOLD:
            if t + hd >= len(idx):
                continue
            fwd = C[t + hd] / O[t + 1] - 1 - COST
            for gi, gr in enumerate(groups):
                r = fwd[gr]
                r = r[np.isfinite(r)]
                if len(r):
                    rows.append((idx[t], hd, GROUPS[gi], r.mean(), (r > 0).mean(), len(r)))
    t = pd.DataFrame(rows, columns=["date", "hold", "group", "ret", "win", "n"])
    t.to_pickle(ROOT / "results" / "backtest" / "inst_flow.pkl")
    report(t)


def report(t):
    pd.set_option("display.width", 250)
    for hd in HOLD:
        x = t[t["hold"] == hd]
        tab = {pn: x[(x["date"] >= lo) & (x["date"] < hi)].groupby("group")["ret"].mean() * 100 for pn, lo, hi in PER}
        tab = pd.DataFrame(tab).reindex(GROUPS)
        print(f"\n===== 다음 날 시가 매수 -> {hd}거래일 뒤 종가 (비용 0.5%), 하루 평균 수익률 % =====")
        print(tab.round(2).to_string())
        print("  시장 대비 초과:")
        print((tab - tab.loc["G0 전체"]).drop("G0 전체").round(2).to_string())
        w = x.groupby("group").agg(승률=("win", "mean"), 평균종목수=("n", "mean"), 일수=("ret", "size")).reindex(GROUPS)
        print(w.assign(승률=w["승률"] * 100).round(1).to_string())


if __name__ == "__main__":
    main()
