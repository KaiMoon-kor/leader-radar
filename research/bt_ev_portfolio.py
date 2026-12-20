"""기대값(EV) 기반 비중 / 중단 규칙 / 한국 규칙을 계좌 단위로 비교 (일별 평가, 2005~).

EV 지표 cz = 마지막 수축 깊이(%) ÷ ATR%(20일). 경계 1.77 은 학습 구간(2005~14) 40% 분위수.
변형 (1회 리스크, 평가금액 대비)
- 균등 1%                          : 모든 거래 1%
- EV 차등 0.5/1.5                  : cz<1.77 0.5%, 그 외 1.5%
- EV 낮음 제외                     : cz<1.77 매수 안 함, 그 외 1%
- 중단 규칙                        : 진입 시점까지 '종료된' 최근 N건 평균 R 이 0 미만이면 신규 진입 중지
"""
import numpy as np
import pandas as pd

import bt_portfolio as BP
from backtest import COST

CZ = 1.77


def simulate(t, m, prices, idx, risk_fn, kill_n=None):
    cal = idx.loc["2005-01-01":].index
    paths, meta = [], []
    for r in t.itertuples():
        d = prices.get(r.sym)
        if d is None:
            continue
        c = d["Close"].astype(float).reindex(cal).ffill()
        seg = c.loc[r.entry_date:r.exit_date] / r.entry_px
        if len(seg) == 0:
            continue
        seg.iloc[-1] = r.exit_px / r.entry_px * (1 - COST[m])
        paths.append((cal.searchsorted(seg.index[0]), seg.values, r.stop_pct, risk_fn(r)))
        meta.append((cal.searchsorted(r.exit_date), r.R_E5))
    # 중단 규칙 판단용: 실제 매수 여부와 무관하게 '규칙상 모든 신호'의 종료 결과 (멈춘 동안에도 가상 기록은 계속)
    allx = sorted((cal.searchsorted(r.exit_date), r.R_E5) for r in t.itertuples() if risk_fn(r) > 0)
    starts = {}
    for k, p in enumerate(paths):
        starts.setdefault(p[0], []).append(k)
    cash, eq_hist, open_, done, n_tr = 1.0, [], [], [], 0
    for i in range(len(cal)):
        pos_val = sum(a * paths[k][1][j] for k, a, j in open_)
        eq = cash + pos_val
        stop_new = False
        if kill_n:
            closed = [R for ex, R in allx if ex < i][-kill_n:]
            stop_new = len(closed) >= kill_n and np.mean(closed) < 0
        for k in starts.get(i, []):
            rk = paths[k][3]
            if rk <= 0 or stop_new:
                continue
            amt = min(eq * rk / paths[k][2], eq * 0.25, cash)
            if amt < eq * 0.02:
                continue
            cash -= amt
            open_.append([k, amt, 0])
            n_tr += 1
        still = []
        for k, a, j in open_:
            v = paths[k][1]
            if j == len(v) - 1:
                cash += a * v[j]
                done.append(meta[k])
            else:
                still.append([k, a, j + 1])
        open_ = still
        pos_val = sum(a * paths[k][1][j - 1] for k, a, j in open_ if j > 0)
        eq_hist.append(cash + pos_val)
    return pd.Series(eq_hist, index=cal), n_tr


def main():
    import bt2_data as B2
    rows = []
    for m in ("US", "KR"):
        t = BP.trades(m)
        t = t.assign(cz=t["last_contr"] / (t["atrp"] * 100))
        prices = B2.us_all() if m == "US" else B2.kr_all()
        idx = BP.index_tr(m)
        cal = idx.loc["2005-01-01":].index
        ir = idx.pct_change().reindex(cal).fillna(0)
        var = {
            "균등 1%": (lambda r: 0.01, None),
            "균등 2%": (lambda r: 0.02, None),
            "EV 차등 0.5/1.5%": (lambda r: 0.005 if r.cz < CZ else 0.015, None),
            "EV 차등 0.5/2%": (lambda r: 0.005 if r.cz < CZ else 0.02, None),
            "EV 낮음 제외 1%": (lambda r: 0.0 if r.cz < CZ else 0.01, None),
            "EV 낮음 제외 1.5%": (lambda r: 0.0 if r.cz < CZ else 0.015, None),
            "균등 1% + 중단(20건)": (lambda r: 0.01, 20),
            "균등 1% + 중단(50건)": (lambda r: 0.01, 50),
            "EV 낮음 제외 1% + 중단(20건)": (lambda r: 0.0 if r.cz < CZ else 0.01, 20),
            "EV 낮음 제외 1% + 중단(50건)": (lambda r: 0.0 if r.cz < CZ else 0.01, 50),
        }
        series = {"지수 (배당 포함)": (1 + ir).cumprod()}
        ntr = {}
        for name, (fn, kill) in var.items():
            series[name], ntr[name] = simulate(t, m, prices, idx, fn, kill)
        for name, eq in series.items():
            for pname, a, b in BP.PERIODS:
                e = eq.loc[a:b]
                if len(e) < 50:
                    continue
                rows.append({"시장": m, "변형": name, "구간": pname, **BP.metrics(e / e.iloc[0]), "거래": ntr.get(name)})
        # 거래 단위 요약
        for lo, hi, lab in [(0, CZ, "cz 낮음"), (CZ, 99, "cz 높음")]:
            g = t[(t.cz >= lo) & (t.cz < hi)]
            print(m, lab, len(g), "평균R", round(g["R_E5"].mean(), 2),
                  {p: (round(g.loc[(g.entry_date >= a) & (g.entry_date <= b), "R_E5"].mean(), 2),
                       int(((g.entry_date >= a) & (g.entry_date <= b)).sum())) for p, a, b in BP.PERIODS[:3]})
    o = pd.DataFrame(rows)
    o.to_csv(BP.OUT / "bt_ev_portfolio.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 230)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
