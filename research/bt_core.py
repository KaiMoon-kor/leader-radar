"""지수 기본 + 신호 시 개별주 (코어-새틀라이트) : 지수 레버리지 비율별 비교.

지수 부분 레버리지 L = 1배 ETF (2-L) + 2배 ETF (L-1) 로 구성 (1 <= L <= 2), 매일 비율 유지 근사.
2배 ETF 일간 수익률 = 2 × 지수 - 연 1% 비용.
'200일선 조건' = 지수가 200일선 위일 때만 L, 아래면 1배 (전날 종가 기준으로 판정).
개별주: v4 규칙 신호, 1회 리스크 1%, 종목당 25%, 매수 자금은 지수에서 빼고 청산하면 지수로 복귀.
"""
import numpy as np
import pandas as pd

import bt_portfolio as BP
from bt_analyze import OUT

LEVS = [1.0, 1.25, 1.5, 2.0]
PERIODS = BP.PERIODS


def lev_ret(ir, L, above=None):
    two = 2 * ir - 0.01 / 252
    Lt = np.full(len(ir), L) if above is None else np.where(above, L, 1.0)
    return (2 - Lt) * ir + (Lt - 1) * two


def main():
    import bt2_data as B2
    rows = []
    curves = {}
    for m in ["US", "KR"]:
        prices = B2.us_all() if m == "US" else B2.kr_all()
        idx = BP.index_tr(m)
        cal = idx.loc["2005-01-01":].index
        ir = idx.pct_change().reindex(cal).fillna(0).values
        c = idx.reindex(cal)
        above = (c > c.rolling(200, min_periods=150).mean()).shift(1).fillna(False).values
        series = {}
        for L in LEVS:
            for cond in (False, True):
                if cond and L == 1.0:
                    continue
                lr = lev_ret(ir, L, above if cond else None)
                tag = f"{L:g}배" + (" (200일선 위에서만)" if cond else "")
                series[f"지수만 {tag}"] = pd.Series((1 + lr).cumprod(), index=cal)
                eq, inv, n = BP.simulate(m, 0.01, True, prices, idx, idle_ret=lr)
                series[f"지수 {tag} + 개별주"] = eq
        for name, eq in series.items():
            for pname, a, b in PERIODS:
                e = eq.loc[a:b]
                if len(e) < 50:
                    continue
                rows.append({"market": m, "구성": name, "구간": pname, **BP.metrics(e / e.iloc[0])})
        curves[m] = pd.DataFrame(series).resample("ME").last()
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "core_leverage.csv", index=False, encoding="utf-8-sig")
    for m, cv in curves.items():
        cv.to_csv(OUT / f"core_curve_{m}.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 230)
    print(o[o["구간"].isin(["전체 2005~", "2015~2024", "2025~"])].to_string(index=False))


if __name__ == "__main__":
    main()
