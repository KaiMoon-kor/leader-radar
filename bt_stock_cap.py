"""주도주 비중 규칙 비교: 신호마다 지수에서 빼서 사는 지금 방식 vs 주도주 총비중 상한 등.

기반: bt_combined (지수 '변경 규칙' + 주도주 v5 거래, 원화, 2005~).
변형
- 현재      : 1회 리스크 1%, 종목당 25% 이하, 총비중 상한 없음 (지수 몫에서 계속 뺌)
- 총비중 상한 X% : 주도주 합계가 계좌의 X% 를 넘으면 새 신호는 건너뜀
- 종목 수 상한 : 동시 보유 N 종목
- 리스크 0.5% / 1.5%
판단: 세 구간 중 2곳 이상에서 샤프가 현재보다 나은가.
"""
import contextlib
import io

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt_combined as BC
BP, COST = BC.BP, BC.COST


def paths_of(m, cal, fxlvl, prices):
    t = BP.trades(m)
    if m == "US":
        t = t[(t["last_contr"] / (t["atrp"] * 100)) >= 1.77]
    fx = fxlvl.values if m == "US" else np.ones(len(cal))
    out = []
    for r in t.itertuples():
        d = prices.get(r.sym)
        if d is None or r.entry_date < cal[0]:
            continue
        c = d["Close"].astype(float).reindex(cal).ffill()
        seg = c.loc[r.entry_date:r.exit_date] / r.entry_px
        if len(seg) == 0:
            continue
        seg.iloc[-1] = r.exit_px / r.entry_px * (1 - COST[m])
        i0 = cal.searchsorted(seg.index[0])
        out.append((i0, seg.values * fx[i0:i0 + len(seg)] / fx[i0], r.stop_pct))
    return out


def sim(m, cal, idle, above, paths, risk=0.01, pos_max=0.25, cap=9.9, max_n=99):
    starts = {}
    for k, p in enumerate(paths):
        starts.setdefault(p[0], []).append(k)
    ir = idle.values
    cash, eq_hist, expo, open_ = 1.0, [], [], []
    for i in range(len(cal)):
        cash *= 1 + ir[i]
        held = sum(a * paths[k][1][j] for k, a, j in open_)
        eq = cash + held
        rk = risk * (0.5 if (m == "KR" and not above[i]) else 1.0)
        for k in starts.get(i, []):
            if len(open_) >= max_n:
                break
            room = eq * cap - held
            amt = min(eq * rk / paths[k][2], eq * pos_max, cash, room)
            if amt < eq * 0.02:
                continue
            cash -= amt
            held += amt
            open_.append([k, amt, 0])
        still = []
        for k, a, j in open_:
            v = paths[k][1]
            if j == len(v) - 1:
                cash += a * v[j]
            else:
                still.append([k, a, j + 1])
        open_ = still
        h = sum(a * paths[k][1][j - 1] for k, a, j in open_ if j > 0)
        eq_hist.append(cash + h)
        expo.append(h / (cash + h))
    return pd.Series(eq_hist, index=cal), pd.Series(expo, index=cal)


VARIANTS = {
    "지수만 (주도주 안 삼)": dict(cap=0.0),
    "현재 (상한 없음)": dict(),
    "총비중 상한 30%": dict(cap=0.30),
    "총비중 상한 50%": dict(cap=0.50),
    "총비중 상한 70%": dict(cap=0.70),
    "종목 4개까지": dict(max_n=4),
    "종목 8개까지": dict(max_n=8),
    "리스크 0.5%": dict(risk=0.005),
    "리스크 1.5%": dict(risk=0.015),
    "리스크 1.5% · 상한 50%": dict(risk=0.015, cap=0.50),
}


def main():
    import bt2_data as B2
    res = {}
    for m in ("US", "KR"):
        cal, idles, above, fxlvl = BC.index_rules(m)
        idle = idles["변경 규칙"]
        prices = B2.us_all() if m == "US" else B2.kr_all()
        paths = paths_of(m, cal, fxlvl, prices)
        print(f"\n== {'미국' if m == 'US' else '한국'}  거래 {len(paths)}  |  " +
              " | ".join(p for p, _, _ in BP.PERIODS) + "   (연수익 / 최대낙폭 / 샤프)  평균·최대 주도주 비중")
        for lab, kw in VARIANTS.items():
            eq, ex = sim(m, cal, idle, above, paths, **kw)
            res[(m, lab)] = eq
            cells = []
            for pn, lo, hi in BP.PERIODS:
                e = eq.loc[lo:hi]
                mm = BP.metrics(e / e.iloc[0])
                cells.append(f"{mm['CAGR'] * 100:5.1f}% {mm['MDD'] * 100:4.0f}% {mm['샤프']:.2f}")
            print(f"{lab:22s}", " | ".join(cells), f"  {ex.mean():.0%}·{ex.max():.0%}")
    # 미국·한국 반반 합친 계좌 (연 1회 리밸런싱 근사 대신 일간 수익률 평균)
    print("\n== 합친 계좌 (미국 1/3 · 한국 2/3 근사: 미국 + 한국 두 몫)")
    for lab in VARIANTS:
        r = (res[("US", lab)].pct_change().fillna(0) + 2 * res[("KR", lab)].pct_change().fillna(0)) / 3
        eq = (1 + r.dropna()).cumprod()
        cells = []
        for pn, lo, hi in BP.PERIODS:
            e = eq.loc[lo:hi]
            mm = BP.metrics(e / e.iloc[0])
            cells.append(f"{mm['CAGR'] * 100:5.1f}% {mm['MDD'] * 100:4.0f}% {mm['샤프']:.2f}")
        print(f"{lab:22s}", " | ".join(cells))


if __name__ == "__main__":
    main()
