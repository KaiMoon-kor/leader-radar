"""전략 vs 지수 vs 지수 2배 vs 혼합 (일별 평가, 2005~).

전략: bt2 거래 중 v4 실전 규칙 통과분 (미국: 손익비3 캡없음 + S&P 200일선 위 / 한국: 손익비3 캡 + 마지막 수축 8% 이하)
  - 1회 리스크 = 평가금액 × risk (1% / 2%), 종목당 최대 25%, 현금 한도 내 (레버리지 없음)
  - 같은 날 신호는 RS 높은 순
  - '현금' 변형: 놀고 있는 돈은 0%  /  '대기자금 지수' 변형: 놀고 있는 돈은 지수 ETF에 둠
지수: 미국 SPY, 한국 KODEX200(069500) 수정주가(배당 포함)
지수 2배: 지수 일간 수익률 × 2 - 연 1% 비용 (매일 리밸런싱되는 레버리지 ETF 근사)
혼합: 일간 수익률 고정 비중 (매일 리밸런싱 근사)
한계: 상장폐지 종목 없음(전략에 유리), 세금 제외, 슬리피지는 비용(미국 0.2%, 한국 0.5%)만.
"""
import json
import pickle

import numpy as np
import pandas as pd

from backtest import COST
from bt_analyze import OUT
from bt_data import BT

PERIODS = [("2005~2014", "2005-01-01", "2014-12-31"), ("2015~2024", "2015-01-01", "2024-12-31"),
           ("2025~", "2025-01-01", "2100-01-01"), ("전체 2005~", "2005-01-01", "2100-01-01")]


def index_tr(m):
    p = BT / f"tr_{m}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    import yfinance as yf
    sym = "SPY" if m == "US" else "069500.KS"
    s = yf.download(sym, start="2003-01-01", auto_adjust=True, progress=False, multi_level_index=False)["Close"].dropna()
    p.write_bytes(pickle.dumps(s))
    return s


def trades(m):
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t = t[t["market"] == m].copy()
    for c in ("entry_date", "exit_date"):
        t[c] = pd.to_datetime(t[c])
    base = (t["grade"] != "C") & (t["rs"] >= 80) & (t["dist"] >= -0.03)
    if m == "US":
        rule = base & (t["rr_unc"] >= 3) & (t["regime"] == 1)
    else:
        rule = base & (t["rr_cap"] >= 3) & (t["last_contr"] <= 8)
    return t[rule & (t["entry_date"] >= "2005-01-01")].sort_values(["entry_date", "rs"], ascending=[True, False])


def simulate(m, risk, idle_index, prices, idx, idle_ret=None):
    """idle_ret: 놀고 있는 돈의 일간 수익률 배열 (주면 idle_index 대신 사용, 예: 레버리지 지수)."""
    t = trades(m)
    cal = idx.loc["2005-01-01":].index
    ir = idx.pct_change().reindex(cal).fillna(0).values
    if idle_ret is not None:
        ir, idle_index = np.asarray(idle_ret), True
    # 거래별 가치 경로 (진입가 대비 배수)
    paths = []
    for r in t.itertuples():
        d = prices.get(r.sym)
        if d is None:
            continue
        c = d["Close"].astype(float).reindex(cal).ffill()
        seg = c.loc[r.entry_date:r.exit_date] / r.entry_px
        if len(seg) == 0:
            continue
        seg.iloc[-1] = r.exit_px / r.entry_px * (1 - COST[m])
        paths.append((cal.searchsorted(seg.index[0]), seg.values, r.stop_pct))
    starts = {}
    for k, (i0, v, sp) in enumerate(paths):
        starts.setdefault(i0, []).append(k)
    cash, eq_hist, invested_hist = 1.0, [], []
    open_ = []            # [path_idx, 진입 금액, 진행일]
    for i in range(len(cal)):
        if idle_index:
            cash *= 1 + ir[i]
        # 평가
        pos_val = sum(a * paths[k][1][j] for k, a, j in open_)
        eq = cash + pos_val
        # 신규 진입 (당일 진입가 기준)
        for k in starts.get(i, []):
            sp = paths[k][2]
            amt = min(eq * risk / sp, eq * 0.25, cash)
            if amt < eq * 0.02:
                continue
            cash -= amt
            open_.append([k, amt, 0])
        # 청산
        still = []
        for k, a, j in open_:
            v = paths[k][1]
            if j == len(v) - 1:
                cash += a * v[j]
            else:
                still.append([k, a, j + 1])
        open_ = still
        pos_val = sum(a * paths[k][1][j - 1] for k, a, j in open_ if j > 0)
        eq_hist.append(cash + pos_val)
        invested_hist.append(pos_val / (cash + pos_val) if cash + pos_val > 0 else 0)
    return pd.Series(eq_hist, index=cal), float(np.mean(invested_hist)), len(paths)


def metrics(eq):
    r = eq.pct_change().dropna()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / yrs) - 1 if yrs > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()
    vol = r.std() * np.sqrt(252)
    yr = eq.resample("YE").last().pct_change().dropna()
    return {"CAGR": round(cagr, 4), "MDD": round(dd, 4), "변동성": round(vol, 3),
            "샤프": round(r.mean() * 252 / vol, 2) if vol > 0 else None,
            "최악 연도": round(yr.min(), 3) if len(yr) else None}


def main():
    import bt2_data as B2
    out, curves = [], {}
    for m in ["US", "KR"]:
        prices = B2.us_all() if m == "US" else B2.kr_all()
        idx = index_tr(m)
        cal = idx.loc["2005-01-01":].index
        ir = idx.pct_change().reindex(cal).fillna(0)
        series = {"지수 (배당 포함)": (1 + ir).cumprod(),
                  "지수 2배": (1 + 2 * ir - 0.01 / 252).cumprod()}
        info = {}
        for risk in (0.01, 0.02):
            for idle in (False, True):
                eq, inv, n = simulate(m, risk, idle, prices, idx)
                name = f"전략 리스크{int(risk * 100)}% · {'대기자금 지수' if idle else '현금'}"
                series[name] = eq
                info[name] = {"평균 투자비중": round(inv, 2), "거래": n}
        s1 = series["전략 리스크1% · 현금"].pct_change().fillna(0)
        series["혼합 지수50 + 전략50"] = (1 + 0.5 * ir + 0.5 * s1).cumprod()
        series["혼합 지수2배 50 + 전략50"] = (1 + 0.5 * (2 * ir - 0.01 / 252) + 0.5 * s1).cumprod()
        for name, eq in series.items():
            for pname, a, b in PERIODS:
                e = eq.loc[a:b]
                if len(e) < 50:
                    continue
                out.append({"market": m, "전략": name, "구간": pname, **metrics(e / e.iloc[0]), **info.get(name, {})})
        curves[m] = pd.DataFrame(series).resample("ME").last()
    o = pd.DataFrame(out)
    o.to_csv(OUT / "portfolio_vs_index.csv", index=False, encoding="utf-8-sig")
    for m, c in curves.items():
        c.to_csv(OUT / f"portfolio_curve_{m}.csv", encoding="utf-8-sig")
    pd.set_option("display.width", 230)
    print(o.to_string(index=False))


if __name__ == "__main__":
    main()
