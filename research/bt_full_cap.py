"""현재 규칙 전부를 넣은 계좌 전체에서 '주도주 총비중 상한' 비교 (원화, 2005-06~).

- 세 칸(미국·코스피·코스닥) 1/3씩, 매년 1월 첫 거래일에 1/3로 맞춤 (팔 돈은 각 칸의 지수 몫에서만)
- 각 칸의 지수 몫: 지금 쓰는 지수 규칙 (bt_mkt_alloc: 미국·코스피 규칙, 코스닥 계절 규칙)
- 주도주(v5): 미국 v4 + cz>=1.77 -> 미국 칸 / 한국 v4 -> 코스피 종목은 코스피 칸, 코스닥 종목은 코스닥 칸
  1회 리스크 = 계좌 전체 평가액이 아니라 '그 칸' 평가액 × 1% (한국은 코스피 200일선 아래면 0.5%), 종목당 그 칸의 25% 이하,
  동시 보유 8종목(칸마다), 그 칸 지수 몫에서 빼서 삼. 청산은 bt2 결과(손절·거래량 실린 50일선).
- 변형: 칸마다 주도주 합계 상한 없음 / 30% / 50% / 70%
한계: 상장폐지 종목 없음, 한국 시장 구분은 현재 상장 기준, 세금 제외.
"""
import contextlib
import io

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt_mkt_alloc as A
    import bt_portfolio as BP
    import bt2_data as B2
    import data as DD
from backtest import COST

cal, S = A.cal, A.S
KEYS = ["US", "KS", "KQ"]
IDLE = {k: (S[k]["w"] * S[k]["on"] + (1 - S[k]["w"]) * S[k]["sh"]).values for k in KEYS}
_, _, _, ab_kr, *_ = A.D.setup("KR")
above_kr = pd.Series(ab_kr, index=A.D.setup("KR")[0]).reindex(cal).ffill().fillna(False).astype(bool).values
fx = A.D.px["KRW=X"].reindex(cal).ffill().values


def build_paths():
    out = {k: [] for k in KEYS}
    us = BP.trades("US")
    us = us[(us["last_contr"] / (us["atrp"] * 100)) >= 1.77]
    kr = BP.trades("KR")
    kl = DD.kr_listing().set_index("Code")["Market"].astype(str)
    for m, t, prices in (("US", us, B2.us_all()), ("KR", kr, B2.kr_all())):
        for r in t.itertuples():
            d = prices.get(r.sym)
            if d is None or r.entry_date < cal[0]:
                continue
            c = d["Close"].astype(float).reindex(cal).ffill()
            seg = c.loc[r.entry_date:r.exit_date] / r.entry_px
            if len(seg) == 0 or seg.isna().all():
                continue
            seg = seg.ffill().fillna(1.0)
            seg.iloc[-1] = r.exit_px / r.entry_px * (1 - COST[m])
            i0 = cal.searchsorted(seg.index[0])
            f = fx[i0:i0 + len(seg)] / fx[i0] if m == "US" else 1.0
            k = "US" if m == "US" else ("KQ" if "KOSDAQ" in kl.get(r.sym, "") else "KS")
            out[k].append((i0, seg.values * f, r.stop_pct))
    return out


def sim(paths, cap=9.9, risk=0.01, pos_max=0.25, max_n=8):
    starts = {k: {} for k in KEYS}
    for k in KEYS:
        for n, p in enumerate(paths[k]):
            starts[k].setdefault(p[0], []).append(n)
    cash = {k: 1 / 3 for k in KEYS}
    opn = {k: [] for k in KEYS}
    newyear = ~cal.year.to_series().duplicated().values
    eq_hist, expo = [], []
    for i in range(len(cal)):
        held = {}
        for k in KEYS:
            cash[k] *= 1 + IDLE[k][i]
            held[k] = sum(a * paths[k][n][1][j] for n, a, j in opn[k])
        if newyear[i] and i > 0:                     # 1월: 칸 합계를 1/3씩으로 (지수 몫으로만 옮김)
            tot = sum(cash[k] + held[k] for k in KEYS)
            for k in KEYS:
                cash[k] += tot / 3 - (cash[k] + held[k])
            neg = {k: v for k, v in cash.items() if v < 0}    # 주도주가 1/3을 넘으면 그 칸은 0까지만
            if neg:
                short = -sum(neg.values())
                for k in neg:
                    cash[k] = 0.0
                pos = [k for k in KEYS if cash[k] > 0]
                tp = sum(cash[k] for k in pos)
                for k in pos:
                    cash[k] -= short * cash[k] / tp
        for k in KEYS:
            eq = cash[k] + held[k]
            rk = risk * (0.5 if (k != "US" and not above_kr[i]) else 1.0)
            for n in starts[k].get(i, []):
                if len(opn[k]) >= max_n:
                    break
                amt = min(eq * rk / paths[k][n][2], eq * pos_max, cash[k], eq * cap - held[k])
                if amt < eq * 0.02:
                    continue
                cash[k] -= amt
                held[k] += amt
                opn[k].append([n, amt, 0])
            still = []
            for n, a, j in opn[k]:
                v = paths[k][n][1]
                if j == len(v) - 1:
                    cash[k] += a * v[j]
                else:
                    still.append([n, a, j + 1])
            opn[k] = still
        h = sum(a * paths[k][n][1][j - 1] for k in KEYS for n, a, j in opn[k] if j > 0)
        tot = sum(cash.values()) + h
        eq_hist.append(tot)
        expo.append(h / tot)
    return pd.Series(eq_hist, index=cal), pd.Series(expo, index=cal)


def row(eq):
    cells = []
    for pn, lo, hi in A.PER:
        e = eq.loc[lo:hi]
        m = BP.metrics(e / e.iloc[0])
        cells.append(f"{m['CAGR'] * 100:5.1f}% {m['MDD'] * 100:4.0f}% {m['샤프']:.2f}")
    return " | ".join(cells)


if __name__ == "__main__":
    P = build_paths()
    print("거래 수:", {k: len(v) for k, v in P.items()})
    print(f"{'':20s}", " | ".join(f"{p:^18s}" for p, _, _ in A.PER), "  주도주 비중 평균·최대 (계좌 전체)")
    idx_only, _ = sim(P, cap=0.0)
    print(f"{'지수 규칙만':20s}", row(idx_only))
    for lab, kw in [("현재 (상한 없음)", {}), ("칸마다 상한 30%", dict(cap=0.30)),
                    ("칸마다 상한 50%", dict(cap=0.50)), ("칸마다 상한 70%", dict(cap=0.70))]:
        eq, ex = sim(P, **kw)
        print(f"{lab:20s}", row(eq), f"  {ex.mean():.0%}·{ex.max():.0%}")
