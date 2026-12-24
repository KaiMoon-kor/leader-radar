"""감사: 실제 레이더 운영 방식대로 백테스트. python research/audit_live.py run | report

기존 bt3 와 실제 운영의 차이 (코드로 확인, 2026-12-24)
  1) bt3 는 매주 마지막 거래일에만 신호. 실제는 매일
  2) bt3 는 '피벗 근접'(아직 돌파 전) 종목만. 실제는 '매수 검토'(이미 돌파, 피벗 +5% 이내)도 매수 신호
  3) bt3 는 규칙을 통과 못 한 셋업의 거래가 진행 중이면 그 종목의 다음 신호를 막음. 실제는 규칙 통과분만 기록
  4) 실제는 같은 자리(손절 0.5%·진입 2% 이내)를 한 번만 기록 (track.same_setup)
변형: W=매주·근접만(규칙 먼저 적용), D=매일·근접만, L=매일·근접+돌파(실제 운영, 같은 자리 한 번)
진입·손절·청산·비용은 bt2 와 같음.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bt3
from backtest import COST, indicators
from bt2 import MIN_VAL, exit_sim

PER = {"US": [("1985~04", "1985", "2004"), ("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2100"), ("2005~", "2005", "2100")],
       "KR": [("1991~04", "1991", "2004"), ("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2100"), ("2005~", "2005", "2100")]}


def one(args):
    import analysis as A
    sym, mkt, df, rs, reg = args
    x = indicators(df)
    a = {k: x[k].values for k in x.columns}
    dates = x.index
    n = len(x)
    wk = pd.Series(dates.isocalendar().week.values * 10000 + dates.year.values, index=dates)
    we = (wk != wk.shift(-1)).values
    rsv = rs.reindex(dates).values
    rg = reg.reindex(dates).ffill().values
    cand = [i for i in range(260, n - 2) if a["tt"][i] and rsv[i] >= 80 and (mkt == "KR" or rg[i] == 1)]
    sig = {}
    for i in cand:
        sl = slice(i - 129, i + 1)
        b = A.analyze_base_arr(a["h"][sl], a["l"][sl], a["c"][sl], a["v"][sl], a["atrp"][i])
        if b is None or b["state"] in ("연장", "형성 중") or A.grade(b) == "C":
            continue
        rr = A.risk_reward(b, None, a["hist"][i], cap=mkt == "KR")
        e, s = rr["entry"], rr["stop"]
        if s <= 0 or e <= s:
            continue
        if mkt == "US" and (not rr["rr"] >= 3 or not b["cz"] >= 1.77):
            continue
        if mkt == "KR" and b["contractions"][-1] > 8:
            continue
        sig[i] = (e, s, b["state"])
    out = []
    for var in ("W", "D", "L"):
        blocked, seen = -1, []
        for i, (e, s, st) in sig.items():
            if i <= blocked or (var == "W" and not we[i]) or (var != "L" and st != "피벗 근접"):
                continue
            if var == "L":
                if any(abs(s0 / s - 1) < 0.005 or abs(e0 / e - 1) < 0.02 for e0, s0 in seen):
                    continue
                seen.append((e, s))
            fill = None
            end = min(n, i + 6)
            for j in range(i + 1, end):
                if a["o"][j] > e * 1.03:
                    end = j
                    break
                if a["o"][j] >= e:
                    fill = (a["o"][j], j)
                    break
                if a["h"][j] >= e:
                    fill = (e, j)
                    break
            if fill is None or fill[0] <= s * 1.005:
                if var == "L":
                    blocked = end - 1          # 대기 중에는 같은 종목 새 기록 없음
                continue
            p, j = fill
            xp, k = exit_sim(a, j, p, s, "E5")
            out.append({"var": var, "market": mkt, "sym": sym, "state": st, "sig_date": dates[i], "entry_date": dates[j], "exit_date": dates[k], "rs": rsv[i],
                        "entry_px": p, "exit_px": xp, "stop": s, "stop_pct": 1 - s / p, "R_E5": (xp / p - 1 - COST[mkt]) * p / (p - s), "days_E5": k - j, "over": p / e - 1})
            blocked = k
    return out


def run():
    import bt3_data as B3
    for m in ("US", "KR"):
        t0 = time.time()
        px = B3.us_full() if m == "US" else B3.kr_full()
        c = bt3._index_close(m)
        reg = (c > c.rolling(200).mean()).astype(float)
        close = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32")
        dv = (close * pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float32")).rolling(20, min_periods=15).mean()
        med = dv.median(axis=1).rolling(250, min_periods=20).mean()
        ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
        raw = (0.4 * (close / close.shift(63) - 1) + 0.2 * (close / close.shift(126) - 1) + 0.2 * (close / close.shift(189) - 1) + 0.2 * (close / close.shift(252) - 1)).where(ok)
        cnt = raw.notna().sum(axis=1)
        pct = raw.rank(axis=1, pct=True) * 100
        pct[cnt < 30] = np.nan
        del close, dv, ok, raw
        jobs = [(s, m, d, pct[s].dropna(), reg) for s, d in px.items() if pct[s].max() >= 80]
        del pct
        rows = []
        with ProcessPoolExecutor(max_workers=10) as ex:
            for r in ex.map(one, jobs, chunksize=8):
                rows += r
        pd.DataFrame(rows).to_pickle(bt3.OUT / f"audit_live_{m}.pkl")
        print(m, len(rows), f"{time.time() - t0:.0f}s", flush=True)


def report():
    import bt3_data as B3
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    for m in ("US", "KR"):
        t = pd.read_pickle(bt3.OUT / f"audit_live_{m}.pkl")
        _, old = bt3.v5(m)
        px = B3.us_full() if m == "US" else B3.kr_full()
        ic = bt3._index_close(m)
        sets = {"기존 백테스트 (bt3)": old, "W 매주·돌파 전만 (규칙 먼저)": t[t["var"] == "W"], "D 매일·돌파 전만": t[t["var"] == "D"], "L 매일·돌파 포함 (실제 운영)": t[t["var"] == "L"],
                "  L 중 돌파 대기": t[(t["var"] == "L") & (t["state"] == "피벗 근접")], "  L 중 매수 검토(이미 돌파)": t[(t["var"] == "L") & (t["state"] != "피벗 근접")],
                "    · 거래량 실린 돌파": t[(t["var"] == "L") & (t["state"] == "돌파")], "    · 거래량 약한 돌파": t[(t["var"] == "L") & (t["state"] == "돌파(거래량 약함)")]}
        rows, acc = [], []
        for nm, x in sets.items():
            r = {"방식": nm}
            for pn, lo, hi in PER[m]:
                q = x[(x["entry_date"] >= lo) & (x["entry_date"] <= f"{hi}-12-31")]
                v = q["R_E5"]
                se = v.groupby(q["entry_date"].dt.to_period("M")).sum()
                r[pn] = f"{v.mean():+.2f}±{v.std() / np.sqrt(max(len(v), 1)):.2f} [{len(v)}]"
            rows.append(r)
            if not nm.startswith(" "):
                eq = bt3.portfolio(m, x.sort_values(["entry_date", "rs"], ascending=[True, False]), px, ic)
                z = {"방식": nm}
                for pn, lo, hi in PER[m]:
                    k = bt3.metrics(eq.loc[lo:f"{hi}-12-31"])
                    z[pn] = f"{k['연수익%']:.1f}% ({k['MDD%']:.0f}%) {k['샤프']:.2f}"
                acc.append(z)
        print(f"\n### {m} 거래당 평균R ± 표준오차 [거래수]")
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"### {m} 계좌: 연수익 (최대낙폭) 샤프")
        print(pd.DataFrame(acc).to_string(index=False))
        # 소수 대박 의존도
        for nm in ("기존 백테스트 (bt3)", "L 매일·돌파 포함 (실제 운영)"):
            v = sets[nm][sets[nm]["entry_date"] >= "2005"]["R_E5"].sort_values(ascending=False)
            k = int(len(v) * 0.05)
            print(f"{nm} 2005~: 평균 {v.mean():+.2f}R, 중앙값 {v.median():+.2f}R, 상위 5%({k}건) 빼면 {v.iloc[k:].mean():+.2f}R, 상위 5% 가 전체 이익합의 {v.iloc[:k].sum() / v[v > 0].sum() * 100:.0f}%, "
                  f"비용 0.3%p 더 들면 {(v - 0.003 / sets[nm].loc[v.index, 'stop_pct']).mean():+.2f}R")


if __name__ == "__main__":
    run() if sys.argv[1:] == ["run"] else report()
