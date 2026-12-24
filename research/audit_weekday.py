"""감사 3: bt3 를 신호 요일만 바꿔 5번 복제. python research/audit_weekday.py
기존 bt3 는 '주 마지막 거래일' 신호만 썼다. 규칙(손익비 3, cz 1.77, 수축 8%, 지수 200일선)도 그 표본에서 골랐다.
같은 규칙을 다른 요일에 적용하면 그 규칙들에 대한 사실상 새 표본이 된다 (같은 종목·시기라 완전히 독립은 아님).
블록(진행 중 거래가 있으면 새 신호 없음)도 bt3 처럼 필터 전 셋업 기준.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bt3
from backtest import COST, indicators
from bt2 import MIN_VAL, exit_sim

DAY = ["월", "화", "수", "목", "금"]


def one(args):
    import analysis as A
    sym, mkt, df, rs, reg = args
    x = indicators(df)
    a = {k: x[k].values for k in x.columns}
    dates = x.index
    n = len(x)
    wk = pd.Series(dates.isocalendar().week.values * 10000 + dates.year.values, index=dates)
    we = (wk != wk.shift(-1)).values
    wd = dates.weekday.values
    rsv, rg = rs.reindex(dates).values, reg.reindex(dates).ffill().values
    sig = {}
    for i in range(260, n - 2):
        if not a["tt"][i] or not rsv[i] >= 80:
            continue
        sl = slice(i - 129, i + 1)
        b = A.analyze_base_arr(a["h"][sl], a["l"][sl], a["c"][sl], a["v"][sl], a["atrp"][i])
        if b is None or b["state"] != "피벗 근접":
            continue
        r = A.risk_reward(b, None, a["hist"][i], cap=mkt == "KR")
        e, s = r["entry"], r["stop"]
        if s <= 0 or e <= s:
            continue
        for j in range(i + 1, min(n, i + 6)):
            if a["o"][j] > e * 1.03:
                break
            p = a["o"][j] if a["o"][j] >= e else e if a["h"][j] >= e else None
            if p is not None:
                if p > s * 1.005:
                    xp, k = exit_sim(a, j, p, s, "E5")
                    sig[i] = dict(market=mkt, sym=sym, sig_date=dates[i], entry_date=dates[j], exit_date=dates[k], rs=rsv[i], entry_px=p, exit_px=xp, stop_pct=1 - s / p,
                                  R_E5=(xp / p - 1 - COST[mkt]) * p / (p - s), days_E5=k - j, grade=A.grade(b), rr=r["rr"], cz=b["cz"], lc=b["contractions"][-1], regime=rg[i], _k=k)
                break
    out = []
    for v in ["금(주말)", 0, 1, 2, 3]:
        blk = -1
        for i, r in sig.items():
            if i <= blk or (not we[i] if v == "금(주말)" else (wd[i] != v or we[i])):
                continue
            out.append({**r, "v": v if isinstance(v, str) else DAY[v]})
            blk = r["_k"]
    return out


def main():
    import bt3_data as B3
    pd.set_option("display.width", 250)
    for m in ("US", "KR"):
        f = bt3.OUT / f"audit_weekday_{m}.pkl"
        px = B3.us_full() if m == "US" else B3.kr_full()
        c = bt3._index_close(m)
        if not f.exists():
            reg = (c > c.rolling(200).mean()).astype(float)
            close = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32")
            dv = (close * pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float32")).rolling(20, min_periods=15).mean()
            med = dv.median(axis=1).rolling(250, min_periods=20).mean()
            ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
            raw = (0.4 * (close / close.shift(63) - 1) + 0.2 * (close / close.shift(126) - 1) + 0.2 * (close / close.shift(189) - 1) + 0.2 * (close / close.shift(252) - 1)).where(ok)
            pct = raw.rank(axis=1, pct=True) * 100
            pct[raw.notna().sum(axis=1) < 30] = np.nan
            jobs = [(s, m, d, pct[s].dropna(), reg) for s, d in px.items() if pct[s].max() >= 80]
            rows = []
            with ProcessPoolExecutor(max_workers=10) as ex:
                for r in ex.map(one, jobs, chunksize=8):
                    rows += r
            pd.DataFrame(rows).to_pickle(f)
        t = pd.read_pickle(f)
        t = t[t["entry_date"] >= "2005"]
        B = t[t["grade"] != "C"]
        if m == "US":
            fl = {"지수 200일선 위": B["regime"] == 1, "손익비 3+": B["rr"] >= 3, "cz 1.77+": B["cz"] >= 1.77}
        else:
            fl = {"수축 8% 이하": B["lc"] <= 8, "지수 200일선 위": B["regime"] == 1}
        rule = np.logical_and.reduce([v for k, v in fl.items() if not (m == "KR" and k.startswith("지수"))])
        R = B[rule]
        rows = []
        for v in ["금(주말)"] + DAY[:4]:
            q, z = R[R["v"] == v], t[t["v"] == v]
            r = {"신호 요일": v, "거래": len(q), "평균R": f"{q['R_E5'].mean():+.2f}±{q['R_E5'].std() / np.sqrt(len(q)):.2f}", "필터 전 평균R": round(z["R_E5"].mean(), 2)}
            for pn, lo, hi in (("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2100")):
                r[pn] = round(q[(q["entry_date"] >= lo) & (q["entry_date"] <= f"{hi}-12-31")]["R_E5"].mean(), 2)
            k = bt3.metrics(bt3.portfolio(m, q.sort_values(["entry_date", "rs"], ascending=[True, False]), px, c).loc["2005":])
            r["계좌"] = f"{k['연수익%']:.1f}% ({k['MDD%']:.0f}%) {k['샤프']:.2f}"
            rows.append(r)
        print(f"\n### {m} 같은 규칙, 신호 요일만 다름 (2005~)")
        print(pd.DataFrame(rows).to_string(index=False))
        rows = []
        for nm, q in fl.items():
            r = {"필터 하나씩 (나머지는 적용)": nm}
            oth = np.logical_and.reduce([v for k, v in fl.items() if k != nm and not (m == "KR" and k.startswith("지수"))] or [np.ones(len(B), bool)])
            for v in ["금(주말)"] + DAY[:4]:
                w = (B["v"] == v) & oth
                r[v] = f"{B[w & q]['R_E5'].mean():+.2f}/{B[w & ~q]['R_E5'].mean():+.2f}"
            w = (B["v"] != "금(주말)") & oth
            a, b = B[w & q], B[w & ~q]
            mm = lambda x: x.groupby(x["entry_date"].dt.to_period("M"))["R_E5"].mean()
            ma, mb = mm(a), mm(b)
            r["월~목 차이"] = f"{a['R_E5'].mean() - b['R_E5'].mean():+.2f} (t {(ma.mean() - mb.mean()) / np.sqrt(ma.var() / len(ma) + mb.var() / len(mb)):+.1f})"
            rows.append(r)
        print("통과/탈락 평균R")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
