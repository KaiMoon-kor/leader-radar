"""감사 2: 개별주 매매가 지수를 그냥 들고 있는 것보다 나은가. python research/audit_value.py  (audit_live.py run 먼저)

계좌: 쓰지 않는 돈은 지수(배당 포함: 미국 SPY, 한국 KODEX200 또는 코스피)에 두고, 신호가 나오면 지수에서 빼서 1% 리스크·25% 이하로 매수, 청산하면 지수로.
비교: 지수만 / 지수+개별주 / (유휴 현금 0%) 개별주만. 기간은 2005~ (배당 포함 지수가 있는 구간).
알파: 개별주 계좌(현금형)의 월수익을 지수 월수익에 회귀한 절편 (연율, Newey-West 3).
무작위 대조: 같은 날 같은 수의 '추세+RS80 통과 종목'을 아무 피벗 조건 없이 사는 대신, 같은 기간 지수를 산 경우의 R 과 비교 -> 거래별 초과수익
"""
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
from backtest import COST

PER = [("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2100"), ("2005~", "2005", "2100")]


def sim(m, t, px, ic, itr, idle_index, risk=0.01, cap_n=99):
    cal = ic.loc["2004-12-31":].index
    above = (ic > ic.rolling(200).mean()).reindex(cal).fillna(False).values
    ir = itr.reindex(cal).ffill().pct_change().fillna(0).values if idle_index else np.zeros(len(cal))
    P = {}
    for r in t[t["entry_date"] >= cal[1]].sort_values(["entry_date", "rs"], ascending=[True, False]).itertuples():
        d = px.get(r.sym)
        if d is None:
            continue
        s = d["Close"].astype(float).reindex(cal).ffill().loc[r.entry_date:r.exit_date] / r.entry_px
        if len(s):
            s.iloc[-1] = r.exit_px / r.entry_px * (1 - COST[m])
            P.setdefault(cal.searchsorted(s.index[0]), []).append((s.values, r.stop_pct))
    cash, op, eqs, ex = 1.0, [], [], []
    for i in range(len(cal)):
        cash *= 1 + ir[i]
        eq = cash + sum(a * v[j] for v, a, j in op)
        rk = risk * (0.5 if m == "KR" and not above[i] else 1)
        for v, sp in P.get(i, []):
            amt = min(eq * rk / sp, eq * 0.25, cash)
            if amt < eq * 0.02 or len(op) >= cap_n:
                continue
            cash -= amt
            op.append([v, amt, 0])
        nx = []
        for v, a, j in op:
            if j == len(v) - 1:
                cash += a * v[j]
            else:
                nx.append([v, a, j + 1])
        h = sum(a * v[j - 1] for v, a, j in nx if j > 0)
        op = nx
        eqs.append(cash + h)
        ex.append(h / (cash + h))
    return pd.Series(eqs, index=cal), np.mean(ex)


def alpha(eq, itr, lo, hi):
    a = eq.resample("ME").last().pct_change()
    b = itr.reindex(eq.index).ffill().resample("ME").last().pct_change()
    d = pd.concat([a, b], axis=1).loc[lo:f"{hi}-12-31"].dropna()
    X = np.column_stack([np.ones(len(d)), d.iloc[:, 1]])
    c, *_ = np.linalg.lstsq(X, d.iloc[:, 0], rcond=None)
    e = (d.iloc[:, 0] - X @ c).values
    u = X * e[:, None]
    S = u.T @ u
    for k in range(1, 4):
        g = u[k:].T @ u[:-k]
        S += (1 - k / 4) * (g + g.T)
    iv = np.linalg.inv(X.T @ X)
    return c[0] * 1200, c[0] / np.sqrt((iv @ S @ iv)[0, 0]), c[1]


def main():
    import yfinance as yf
    pd.set_option("display.width", 250)
    y = yf.download(["SPY", "069500.KS"], start="2004-01-01", auto_adjust=True, progress=False)["Close"]
    for m in ("US", "KR"):
        px = B3.us_full() if m == "US" else B3.kr_full()
        ic = bt3._index_close(m)
        itr = y["SPY" if m == "US" else "069500.KS"].dropna()
        if m == "KR":                                   # KODEX200 배당조정 자료가 비면 코스피로 채움
            k = ic.reindex(ic.index.union(itr.index)).ffill()
            r = itr.pct_change().reindex(ic.index).fillna(ic.pct_change())
            itr = (1 + r.fillna(0)).cumprod()
        L = pd.read_pickle(bt3.OUT / f"audit_live_{m}.pkl")
        L = L[L["var"] == "L"]
        _, old = bt3.v5(m)
        rows = []
        res = {"지수만": (itr.reindex(ic.loc["2004-12-31":].index).ffill(), 0)}
        for nm, t in (("기존 백테스트 규칙", old), ("실제 운영 방식", L)):
            res[f"개별주만(현금) · {nm}"] = sim(m, t, px, ic, itr, False)
            res[f"지수+개별주 · {nm}"] = sim(m, t, px, ic, itr, True)
            res[f"지수+개별주 0.5% 리스크 · {nm}"] = sim(m, t, px, ic, itr, True, 0.005)
        for nm, (eq, ex) in res.items():
            r = {"계좌": nm, "평균 주식비중": f"{ex * 100:.0f}%"}
            for pn, lo, hi in PER:
                k = bt3.metrics(eq.loc[lo:f"{hi}-12-31"])
                r[pn] = f"{k['연수익%']:.1f}% ({k['MDD%']:.0f}%) {k['샤프']:.2f}"
            if nm.startswith("개별주만"):
                r["알파 2005~"] = "연 {:+.1f}% (t {:+.1f}, 베타 {:.2f})".format(*alpha(eq, itr, "2005", "2100"))
                r["알파 2015~"] = "연 {:+.1f}% (t {:+.1f})".format(*alpha(eq, itr, "2015", "2100")[:2])
            rows.append(r)
        print(f"\n### {m}  연수익 (최대낙폭) 샤프, 세금 전")
        print(pd.DataFrame(rows).fillna("").to_string(index=False))
        for nm, t in (("기존", old), ("실제 운영", L)):
            q = t[t["entry_date"] >= "2005"].copy()
            i2 = itr.reindex(ic.index).ffill()
            q["idx"] = (i2.reindex(q["exit_date"]).values / i2.reindex(q["entry_date"]).values - 1)
            q["ret"] = q["exit_px"] / q["entry_px"] - 1 - COST[m]
            x = q["ret"] - q["idx"]
            mo = x.groupby(q["entry_date"].dt.to_period("M")).mean()
            print(f"  {nm}: 거래당 수익 {q['ret'].mean() * 100:+.2f}%, 같은 기간 지수 {q['idx'].mean() * 100:+.2f}%, 초과 {x.mean() * 100:+.2f}% (월별 t {mo.mean() / (mo.std() / np.sqrt(len(mo))):+.1f}), 평균 보유 {q['days_E5'].mean():.0f}일")
            by = q["entry_date"].dt.year
            print("    연도별 초과%:", (x.groupby(by).mean() * 100).round(1).to_dict())


if __name__ == "__main__":
    main()
