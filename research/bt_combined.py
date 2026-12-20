"""계좌 전체: 지수 규칙(남는 돈) + 주도주 매매(v5) 를 함께 (원화, 2005~).

주도주: bt2 거래 중 v5 규칙 통과 (미국: v4 + cz>=1.77 / 한국: v4). 1회 리스크 = 평가금액 × 1% (한국은 코스피 200일선 아래면 0.5%),
  종목당 25% 이하, 현금(=지수 부분) 안에서. 같은 날 신호는 RS 순. 손절·거래량 실린 50일선 청산은 bt2 결과 그대로.
지수 부분: 주도주에 쓰지 않은 돈은 매일 '지수 규칙' 수익률을 받는다
  기존 = 200일선 아래 채권+방어섹터 / 변경 = 최종안 (bt_final 간소화안)
미국 주식은 원화 환산(환율 변화 반영).
"""
import contextlib
import io

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt_final as F
    import bt_portfolio as BP
from backtest import COST

D = F.D


def index_rules(m):
    cal, risk, shelter, above, vix, v3, rv = D.setup(m)
    fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    s = D.BP.index_tr(m).reindex(cal).ffill()
    ir = s.pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    r2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
    yr, mo = cal.year.values, cal.month.values
    th = F.D4.thrust_series(cal).shift(1).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
    use = dict(a=1, b=1, c=0, d=0, e=1, f=1) if m == "US" else dict(a=1, b=1, c=1, d=0, e=0, f=0, g=0)
    w, L = F.engine(above, vix.values, v3.values, th, yr, mo, {k: bool(v) for k, v in use.items()})
    if m == "KR":
        w = np.where((yr % 2 == 0) & (mo <= 9), w * 0.5, w)
    ab = pd.Series(above.astype(float), index=cal)
    old = ab * risk + (1 - ab) * shelter
    new = F.port(cal, risk, r2, shelter, w, L)
    hold = risk
    fxlvl = D.px["KRW=X"].reindex(cal).ffill()
    return cal, {"지수 계속 보유": hold, "기존 규칙": old, "변경 규칙": new}, above, fxlvl


def sim(m, cal, idle, above, fxlvl, prices, with_stocks=True):
    t = BP.trades(m)
    if m == "US":
        t = t[(t["last_contr"] / (t["atrp"] * 100)) >= 1.77]
    paths = []
    if with_stocks:
        fx = fxlvl.values if m == "US" else np.ones(len(cal))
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
            fxr = fx[i0:i0 + len(seg)] / fx[i0]
            paths.append((i0, seg.values * fxr, r.stop_pct))
    starts = {}
    for k, p in enumerate(paths):
        starts.setdefault(p[0], []).append(k)
    ir = idle.values
    cash, eq_hist, open_ = 1.0, [], []
    for i in range(len(cal)):
        cash *= 1 + ir[i]
        eq = cash + sum(a * paths[k][1][j] for k, a, j in open_)
        rk = 0.01 * (0.5 if (m == "KR" and not above[i]) else 1.0)
        for k in starts.get(i, []):
            amt = min(eq * rk / paths[k][2], eq * 0.25, cash)
            if amt < eq * 0.02:
                continue
            cash -= amt
            open_.append([k, amt, 0])
        still = []
        for k, a, j in open_:
            v = paths[k][1]
            if j == len(v) - 1:
                cash += a * v[j]
            else:
                still.append([k, a, j + 1])
        open_ = still
        eq_hist.append(cash + sum(a * paths[k][1][j - 1] for k, a, j in open_ if j > 0))
    return pd.Series(eq_hist, index=cal)


def fmt(eq):
    out = []
    for pn, lo, hi in BP.PERIODS:
        e = eq.loc[lo:hi]
        mm = BP.metrics(e / e.iloc[0])
        out.append(f"{mm['CAGR'] * 100:.1f}% ({mm['MDD'] * 100:.0f}%)")
    return " | ".join(out)


if __name__ == "__main__":
    import bt2_data as B2
    for m in ("US", "KR"):
        cal, idles, above, fxlvl = index_rules(m)
        prices = B2.us_all() if m == "US" else B2.kr_all()
        print(f"\n== {'미국' if m == 'US' else '한국(코스피 규칙 + 한국 주도주)'}  연수익 (최대낙폭): " + " | ".join(p for p, _, _ in BP.PERIODS))
        for lab, idle in idles.items():
            print(f"{lab + ' (지수만)':28s}", fmt((1 + idle).cumprod()))
            print(f"{lab + ' + 주도주 매매':28s}", fmt(sim(m, cal, idle, above, fxlvl, prices)))
