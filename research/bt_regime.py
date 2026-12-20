"""시장 환경 규칙 검증: S&P500 1950~, KOSPI 1997~.

지수가 50/200일선 위·아래일 때 이후 수익률이 어떻게 달랐는지,
'200일선 위에서만 보유' 규칙이 매수 후 보유 대비 어땠는지.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import bt_data as B

OUT = Path(__file__).resolve().parent.parent / "results" / "backtest"
OUT.mkdir(parents=True, exist_ok=True)


def stats_equity(ret: pd.Series):
    eq = (1 + ret.fillna(0)).cumprod()
    yrs = len(ret) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = (eq / eq.cummax() - 1).min()
    vol = ret.std() * np.sqrt(252)
    sharpe = ret.mean() * 252 / vol if vol > 0 else np.nan
    return {"cagr": cagr, "mdd": mdd, "vol": vol, "sharpe": sharpe}


def study(name, df, start):
    c = df["Close"].astype(float)
    s50, s200 = c.rolling(50).mean(), c.rolling(200).mean()
    d = pd.DataFrame({"c": c, "above50": c > s50, "above200": c > s200,
                      "s200_up": s200 > s200.shift(20)}).loc[start:]
    for n in (20, 60, 120):
        d[f"fwd{n}"] = c.shift(-n).loc[start:] / d["c"] - 1
    states = {
        "200일선 위 + 50일선 위": d["above200"] & d["above50"],
        "200일선 위 + 50일선 아래": d["above200"] & ~d["above50"],
        "200일선 아래 + 50일선 위": ~d["above200"] & d["above50"],
        "200일선 아래 + 50일선 아래": ~d["above200"] & ~d["above50"],
    }
    rows = []
    for k, m in states.items():
        x = d[m]
        rows.append({"index": name, "state": k, "share": m.mean(),
                     **{f"fwd{n}_mean": x[f"fwd{n}"].mean() for n in (20, 60, 120)},
                     **{f"fwd{n}_win": (x[f"fwd{n}"] > 0).mean() for n in (20, 60, 120)},
                     "fwd60_p10": x["fwd60"].quantile(0.1)})
    # 전략 비교 (신호는 종가, 다음날부터 반영)
    r = c.pct_change().loc[start:]
    sig200 = d["above200"].shift(1).fillna(False)
    sig_both = (d["above200"] & d["above50"]).shift(1).fillna(False)
    strat = {"매수 후 보유": stats_equity(r),
             "200일선 위에서만 보유": stats_equity(r.where(sig200, 0)),
             "50·200일선 모두 위에서만 보유": stats_equity(r.where(sig_both, 0))}
    return rows, {name: strat}


def main():
    rows, strat = [], {}
    for name, sym, start in [("S&P500", "^GSPC", "1950-01-01"), ("KOSPI", "^KS11", "1998-01-01")]:
        df = B.index(sym)
        r, s = study(name, df, start)
        rows += r
        strat.update(s)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "regime_states.csv", index=False, encoding="utf-8-sig")
    (OUT / "regime_strategies.json").write_text(json.dumps(strat, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(t.round(3).to_string())
    for k, v in strat.items():
        print(k)
        for s, m in v.items():
            print(f"  {s:20s} CAGR {m['cagr']:.2%}  MDD {m['mdd']:.1%}  Sharpe {m['sharpe']:.2f}")


if __name__ == "__main__":
    main()
