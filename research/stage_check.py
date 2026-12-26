"""지수별 · 국면별 시나리오 재검증 (2026-12-26, 사용자 지시). python research/stage_check.py  -> results/backtest/stage_check.json + 화면 표

국면 (그 시장 지수의 전날 종가): 상승장 = 200일선·50일선 위 / 조정 = 200일선 위·50일선 아래 / 하락장 = 200일선 아래
지수: 미국 S&P500, 코스피, 코스닥.
1) 지수: 국면별 다음 날 수익(연환산)·변동성·일수, 국면별 지수 비중을 바꾼 단순 전략(현금 0%, 비용 0.1%)
2) 개별주: 실제 운영 방식 거래(audit_live L: 매일 신호·돌파 포함) 거래당 R 을 그 종목 시장 지수 국면으로 나눔,
   계좌(1회 리스크 1%, 남는 돈 현금)를 '모든 국면 / 상승장만 / 200일선 위' 로
3) 전체 규칙 계좌(full_rules, 세 칸 1/3): 지수만 / + 미국 개별주(200일선만 = v6.1) / + 미국 개별주(상승장만 = v6.5) /
   + 한국 개별주(지금) / + 한국 개별주(상승장만)
"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3

with contextlib.redirect_stdout(io.StringIO()):
    import full_rules as FR

OUT = Path(__file__).resolve().parents[1] / "results" / "backtest" / "stage_check.json"
STAGES = ("상승장", "조정", "하락장")
IDX = {"US": ("미국 S&P500", "GSPC"), "KS": ("코스피", "KOSPI"), "KQ": ("코스닥", "KOSDAQ")}


def stage_of(c):
    m200, m50 = c.rolling(200).mean(), c.rolling(50).mean()
    return pd.Series(np.where(c < m200, "하락장", np.where(c > m50, "상승장", "조정")), c.index).where(m200.notna())


def met(r):
    r = r.dropna()
    eq = (1 + r).cumprod()
    y = len(r) / 252
    return {"cagr": round((eq.iloc[-1] ** (1 / y) - 1) * 100, 1), "mdd": round((eq / eq.cummax() - 1).min() * 100, 0),
            "sharpe": round(r.mean() / r.std() * np.sqrt(252), 2)}


def emet(eq):
    k = bt3.metrics(eq)
    return {"cagr": float(k["연수익%"]), "mdd": float(k["MDD%"]), "sharpe": float(k["샤프"])}


def main():
    ix = B3.indices()
    res = {"index": {}, "stocks": {}, "account": {}}
    PER = [("2005~14", "2005", "2014-12-31"), ("2015~", "2015", "2100")]
    # 1) 지수
    for k, (nm, key) in IDX.items():
        c = ix[key]["Close"].astype(float).dropna()
        st = stage_of(c)
        r_next = c.pct_change().shift(-1)
        per = ([(f"{c.index[0].year + 1}~2004", str(c.index[0].year + 1), "2004-12-31")] if c.index[0].year < 2000 else []) + PER
        d = {"name": nm, "today": {"date": str(c.index[-1].date()), "stage": st.iloc[-1],
                                   "vs200": round(float(c.iloc[-1] / c.rolling(200).mean().iloc[-1] - 1) * 100, 1),
                                   "vs50": round(float(c.iloc[-1] / c.rolling(50).mean().iloc[-1] - 1) * 100, 1)}, "periods": {}}
        rr, s1 = c.pct_change(), st.shift(1)
        W = {"보유": pd.Series(1.0, c.index), "200일선만": (s1 != "하락장").astype(float),
             "조정 절반": s1.map({"상승장": 1.0, "조정": 0.5, "하락장": 0.0}), "상승장만": (s1 == "상승장").astype(float)}
        for pn, a, b in per:
            q = pd.DataFrame({"s": st, "r": r_next}).loc[a:b].dropna()
            row = {s: {"ret": round(q[q.s == s].r.mean() * 252 * 100, 1), "vol": round(q[q.s == s].r.std() * np.sqrt(252) * 100, 0),
                       "share": round((q.s == s).mean() * 100, 0)} for s in STAGES}
            strat = {}
            for wn, w in W.items():
                w = w.where(s1.notna())
                strat[wn] = met((w * rr - w.diff().abs() * 0.001).loc[a:b])
            d["periods"][pn] = {"stage": row, "strat": strat}
        res["index"][k] = d
    # 2) 개별주 (실제 운영 방식)
    meta = B3.kr_meta()
    for m in ("US", "KR"):
        t = pd.read_pickle(bt3.OUT / f"audit_live_{m}.pkl")
        t = t[(t["var"] == "L") & (t["entry_date"] >= "2005")].copy()
        px = B3.us_full() if m == "US" else B3.kr_full()
        groups = {"US": t} if m == "US" else {"KS": t[t["sym"].map(meta["market"]) == "KOSPI"], "KQ": t[t["sym"].map(meta["market"]) == "KOSDAQ"]}
        for k, x in groups.items():
            ic = ix[IDX[k][1]]["Close"].astype(float).dropna()
            x = x.assign(stage=stage_of(ic).reindex(x["sig_date"], method="ffill").values)
            d = {"R": {s: {"avgR": round(float(x[x.stage == s]["R_E5"].mean()), 2), "n": int((x.stage == s).sum()),
                           "se": round(float(x[x.stage == s]["R_E5"].std() / np.sqrt(max((x.stage == s).sum(), 1))), 2)} for s in STAGES}, "acct": {}}
            gate = bt3._index_close(m).dropna()
            for fn, q in (("모든 국면", x), ("상승장만", x[x.stage == "상승장"]), ("200일선 위", x[x.stage != "하락장"])):
                q = q.sort_values(["entry_date", "rs"], ascending=[True, False])
                eq = bt3.portfolio(m, q, px, gate)
                d["acct"][fn] = {pn: emet(eq.loc[a:b]) for pn, a, b in PER + [("2005~", "2005", "2100")]}
            res["stocks"][k] = d
    # 3) 전체 규칙 계좌
    S = FR.rules()
    B = {k: FR.sleeve(S, k) for k in S}
    base = FR.account(B)
    us200, n200 = FR.live_trades("US", S, meta, stage=False)
    usb, nb = FR.live_trades("US", S, meta, stage=True)
    ks, nks = FR.live_trades("KS", S, meta, stage=False)
    ksb, nksb = FR.live_trades("KS", S, meta, stage=True)
    kq, nkq = FR.live_trades("KQ", S, meta, stage=False)
    kqb, nkqb = FR.live_trades("KQ", S, meta, stage=True)
    P3 = [("2010~17", "2010", "2017"), ("2018~26", "2018", "2026"), ("2005~26", "2005", "2026")]
    f = lambda r: {p: dict(zip(("cagr", "mdd", "sharpe"), [round(float(u * v), 2) for u, v in zip(FR.met(r.loc[a:b]), (100, 100, 1))])) for p, a, b in P3}
    acc = {"세 지수 그냥 보유": FR.account({k: S[k]["i"] for k in S}), "지수만 (전체 규칙)": base,
           f"+ 미국 개별주, 200일선만 (v6.1, {n200}건)": FR.account({**B, "US": us200}),
           f"+ 미국 개별주, 상승장만 (v6.5, {nb}건)": FR.account({**B, "US": usb}),
           f"+ 한국 개별주 지금 규칙 ({nks}+{nkq}건)": FR.account({**B, "KS": ks, "KQ": kq}),
           f"+ 한국 개별주 상승장만 ({nksb}+{nkqb}건)": FR.account({**B, "KS": ksb, "KQ": kqb}),
           "+ 미국 상승장만 + 한국 지금 = v6.5 전부 매수 시": FR.account({**B, "US": usb, "KS": ks, "KQ": kq})}
    for nm, r in acc.items():
        res["account"][nm] = f(r)
        if nm.startswith("+"):
            res["account"][nm]["t"], res["account"][nm]["verdict"] = FR.verdict(r, base)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    for k, d in res["stocks"].items():
        print(IDX[k][0], "개별주 R", d["R"], "\n   계좌", d["acct"])
    for nm, v in res["account"].items():
        print(f"{nm:44s}", v)
    print("저장", OUT)


if __name__ == "__main__":
    main()
