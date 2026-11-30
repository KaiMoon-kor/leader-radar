"""방어 아이디어 종합 검증 (원화 기준, 전날 종가 판정, 전환 비용 0.1%).
A. 지수 단독: 200일선 전환 vs 항상 섞어 두기(금/국채) vs 배당주(DVY)·방어 섹터(필수소비재·유틸리티·헬스케어) 대체
B. 한국: 코스닥/코스피 짝수해 규칙 + 방어 자산
C. 주도주까지 포함: 주식 매수 자금을 '지금 들고 있는 것'(지수 또는 방어 자산)에서 빼는 방식
"""
import sys

import numpy as np
import pandas as pd
import yfinance as yf
import FinanceDataReader as fdr

import bt_portfolio as BP

pd.set_option("display.width", 230)
T = ["IEF", "GLD", "DVY", "XLP", "XLU", "XLV", "^IRX", "KRW=X"]
px = yf.download(T, start="2004-01-01", auto_adjust=True, progress=False)["Close"].ffill()
RISK = {"미국": (BP.index_tr("US"), 2.0, True), "코스피": (BP.index_tr("KR"), 2.0, False),
        "코스닥": (fdr.DataReader("KQ11", "2003-01-01")["Close"], 1.0, False)}
PER = BP.PERIODS[:3]


def met(r):
    out = {}
    for pn, lo, hi in PER:
        e = (1 + r.loc[lo:hi]).cumprod()
        m = BP.metrics(e / e.iloc[0])
        out[pn] = (m["CAGR"], m["MDD"], m["샤프"])
    return out


def show(title, res):
    rows = [{"방법": k, **{f"{p} {lab}": v[p][i] for p in v for i, lab in enumerate(("연수익", "낙폭", "샤프"))}} for k, v in res.items()]
    df = pd.DataFrame(rows).set_index("방법")
    print(f"\n=== {title}")
    print(df.round(2).to_string())
    return df


allres = []
cache = {}
for name, (s, L, is_usd) in RISK.items():
    cal = s.loc["2005-06-01":].index
    s = s.reindex(cal).ffill()
    fr = px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    krw = lambda r: (1 + r) * (1 + fr) - 1
    a = {k: px[k].reindex(cal).ffill().pct_change().fillna(0) for k in ("IEF", "GLD", "DVY", "XLP", "XLU", "XLV")}
    ir = s.pct_change().fillna(0)
    above = (s > s.rolling(200, min_periods=150).mean()).shift(1).fillna(False).astype(bool)
    lev = L * ir - (L - 1) * 0.01 / 252
    one = krw(ir) if is_usd else ir
    risk = krw(lev) if is_usd else lev
    D = {"IEF+금": krw(0.5 * a["IEF"] + 0.5 * a["GLD"]), "금": krw(a["GLD"]), "배당주 DVY": krw(a["DVY"]),
         "방어섹터": krw((a["XLP"] + a["XLU"] + a["XLV"]) / 3), "원화현금": pd.Series(0.025 / 252, index=cal)}
    sw = lambda up, dn: pd.Series(np.where(above, up, dn), index=cal) - above.astype(int).diff().abs().fillna(0) * 0.001
    lab = f"{L:g}배"
    R = {
        "1배 계속 보유": one,
        f"{lab} 위 / 1배 아래 (현재 배분 탭)": sw(risk, one),
        f"{lab} 위 / IEF+금 아래": sw(risk, D["IEF+금"]),
        f"{lab} 위 / 금 아래": sw(risk, D["금"]),
        f"{lab} 위 / 배당주 아래": sw(risk, D["배당주 DVY"]),
        f"{lab} 위 / 방어섹터 아래": sw(risk, D["방어섹터"]),
        f"항상 {lab} 80% + 금 20%": 0.8 * risk + 0.2 * D["금"],
        f"항상 {lab} 70% + IEF 15% + 금 15%": 0.7 * risk + 0.3 * D["IEF+금"],
        f"섞기(80/20 금) 위 / IEF+금 아래": sw(0.8 * risk + 0.2 * D["금"], D["IEF+금"]),
        "항상 배당주 DVY 1배 (원화)": D["배당주 DVY"],
        "항상 방어섹터 1배 (원화)": D["방어섹터"],
    }
    if not is_usd:
        yr, mo = cal.year, cal.month
        even = pd.Series(yr % 2 == 0, index=cal)
        even9 = pd.Series((yr % 2 == 0) & (mo <= 9), index=cal)
        base = R[f"{lab} 위 / IEF+금 아래"]
        flip = lambda mask: pd.Series(np.where(mask, D["IEF+금"], base), index=cal) - mask.astype(int).diff().abs().fillna(0) * 0.001
        R["위 + 짝수해 전체 IEF+금"] = flip(even)
        R["위 + 짝수해 1~9월 IEF+금"] = flip(even9)
        cache[name + "_even9"] = even9
    res = {k: met(v) for k, v in R.items()}
    allres.append(show(f"A·B {name} ({'원화 환산' if is_usd else '원화'})", res).assign(시장=name))
    cache[name] = {"cal": cal, "fr": fr, "above": above, "risk_local": lev, "one_local": ir,
                   "def_local": (0.5 * a["IEF"] + 0.5 * a["GLD"]) if is_usd else D["IEF+금"]}
pd.concat(allres).to_csv("results/backtest/defensive2_index.csv", encoding="utf-8-sig")

if "noC" in sys.argv:
    raise SystemExit
# ---------- C. 주도주 포함 (미국: 달러로 계산 후 원화 환산 / 한국: 원화, 대상 지수 = 코스피)
import bt2_data as B2
for m, key in (("US", "미국"), ("KR", "코스피")):
    c = cache[key]
    cal = c["cal"]
    idx = BP.index_tr(m).reindex(cal).ffill()
    prices = B2.us_all() if m == "US" else B2.kr_all()
    ab = c["above"]
    cost = ab.astype(int).diff().abs().fillna(0) * 0.001
    idle = {
        "주식 자금은 지수에서 (현재: 2배 위 / 1배 아래)": np.where(ab, c["risk_local"], c["one_local"]) - cost,
        "2배 위 / IEF+금 아래 — 주식 자금은 들고 있는 것에서": np.where(ab, c["risk_local"], c["def_local"]) - cost,
    }
    if m == "KR":
        e9 = cache["코스피_even9"].reindex(cal).fillna(False).values
        idle["위 + 짝수해 1~9월 IEF+금 — 주식 자금은 들고 있는 것에서"] = np.where(e9, c["def_local"], idle["2배 위 / IEF+금 아래 — 주식 자금은 들고 있는 것에서"])
    res = {}
    for k, ir in idle.items():
        ir = pd.Series(ir, index=cal).fillna(0)
        res[k + " · 지수만"] = met(ir if m == "KR" else (1 + ir) * (1 + c["fr"]) - 1)
        eq, inv, n = BP.simulate(m, 0.01, True, prices, idx, idle_ret=ir.values)
        r = eq.pct_change().fillna(0)
        if m == "US":
            r = (1 + r) * (1 + c["fr"]) - 1
        res[k + " · +주도주"] = met(r)
    show(f"C {key} 주도주 포함 (원화)", res).to_csv(f"results/backtest/defensive2_stocks_{m}.csv", encoding="utf-8-sig")
