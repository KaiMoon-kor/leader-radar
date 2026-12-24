"""사용자 가설 검증 (2026-12-24): '홀수해가 좋은 것은 선거(미국은 미국 선거, 한국은 한국 선거)에 따른 유동성 때문이고, 최근엔 연준보다 정책이 시장을 끈다'
python research/election_cycle.py

결과 전에 고정한 판정
 가설 1 (주가)   미국 홀수해(임기 1·3년차)가 짝수해보다 좋다: 1928~59, 1960~92, 1993~2025 세 구간 중 2곳 이상 + 전체 t >= 2. 1년차와 3년차를 따로도 본다 (2027년은 3년차)
 가설 2 (원인)   홀수해에 유동성이 더 는다: M2 증가, 실질 M2, 정부 부채 증가/GDP, 금융여건(NFCI), 연준 순유동성 중 절반 이상이 같은 방향 + 하나 이상 |t| >= 2
                 그리고 유동성을 통제하면 홀수해 효과가 줄어야 '유동성 때문' 이라 할 수 있다
 가설 3 (한국)   한국 선거(대선·총선·지방선거) 전후로 코스피와 한국 통화량이 달라진다. 미국 주가를 통제해도 남아야 '한국 선거' 효과
 가설 4 (최근)   2017년 이후 주가가 금리(연준)보다 정책 불확실성(무역·재정·세금)에 더 많이 설명된다: 월수익 회귀의 부분 R2, FOMC 날의 변동
 규칙   2배의 '추가 한 배'(지수수익 - 단기금리, 200일선 위인 날)가 임기 연차별로 돈이 됐나
"""
import io
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import bt3_data as B3

DB = Path("data/bt/election.pkl")
H = {"User-Agent": "Mozilla/5.0 (research script)"}
KR_PRES = ["1987-12-16", "1992-12-18", "1997-12-18", "2002-12-19", "2007-12-19", "2012-12-19", "2017-05-09", "2022-03-09", "2025-06-03"]
KR_GEN = ["1992-03-24", "1996-04-11", "2000-04-13", "2004-04-15", "2008-04-09", "2012-04-11", "2016-04-13", "2020-04-15", "2024-04-10"]
KR_LOC = ["1995-06-27", "1998-06-04", "2002-06-13", "2006-05-31", "2010-06-02", "2014-06-04", "2018-06-13", "2022-06-01", "2026-06-03"]


def load():
    if DB.exists():
        return pickle.loads(DB.read_bytes())
    g = lambda u: requests.get(u, headers=H, timeout=60)
    wb = lambda c, i: pd.Series({int(r["date"]): r["value"] for r in g(f"https://api.worldbank.org/v2/country/{c}/indicator/{i}?format=json&per_page=100").json()[1]}).dropna().astype(float).sort_index()
    d = {"gdp": wb("USA", "NY.GDP.MKTP.CD"), "kr_m2": wb("KOR", "FM.LBL.BMNY.ZG"), "kr_cpi": wb("KOR", "FP.CPI.TOTL.ZG")}
    r = g("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/debt_outstanding?page[size]=300&sort=record_date&fields=record_date,debt_outstanding_amt").json()["data"]
    d["debt"] = pd.Series({pd.Timestamp(x["record_date"]).year: float(x["debt_outstanding_amt"]) for x in r})
    e = pd.read_csv(io.StringIO(g("https://www.policyuncertainty.com/media/All_Daily_Policy_Data.csv").text)).dropna()
    d["epu"] = pd.Series(e["daily_policy_index"].astype(float).values, index=pd.to_datetime(e[["year", "month", "day"]].astype(int)))
    for k, u in (("cat", "https://www.policyuncertainty.com/media/Categorical_EPU_Data.xlsx"), ("epu_kr", "https://www.policyuncertainty.com/media/Korea_Policy_Uncertainty_Data.xlsx")):
        x = g(u)
        try:
            d[k] = pd.read_excel(io.BytesIO(x.content))
        except Exception as ex:
            print("못 읽음", k, x.status_code, repr(ex)[:80])
    f = set()
    for u in ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"] + [f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm" for y in range(1996, 2021)]:
        f |= set(re.findall(r"(?:monetary|/)((?:19|20)\d{6})(?:a\d?\.htm|/default\.htm|\.htm|a\.pdf)", g(u).text))
    d["fomc"] = sorted(pd.Timestamp(x) for x in f if re.match(r"(19|20)\d\d(0[1-9]|1[0-2])([0-2]\d|3[01])$", x))
    DB.write_bytes(pickle.dumps(d))
    return d


def tt(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan


def term(y):
    return (y - 2001) % 4 + 1


def ols(y, X):
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    A = np.column_stack([np.ones(len(d)), d.iloc[:, 1:]])
    b, *_ = np.linalg.lstsq(A, d["y"], rcond=None)
    e = d["y"].values - A @ b
    iv = np.linalg.inv(A.T @ A)
    V = iv @ (A.T * e ** 2) @ A @ iv
    return pd.Series(b[1:], X.columns), pd.Series((b / np.sqrt(np.diag(V)))[1:], X.columns), 1 - e.var() / d["y"].var(), len(d)


def main():
    pd.set_option("display.width", 240)
    pd.set_option("display.max_columns", 30)
    d = load()
    ix = B3.indices()
    sp = ix["GSPC"]["Close"].astype(float)
    ks, kq = ix["KOSPI"]["Close"].astype(float), ix["KOSDAQ"]["Close"].astype(float)
    yr = lambda c: (c.groupby(c.index.year).last().pct_change() * 100).dropna().loc[:2025]
    r = yr(sp)
    r.loc[1928] = np.nan
    r = r.dropna()
    print("### 1. 미국 임기 연차별 S&P500 연수익 % (가격)")
    rows = []
    for nm, a, b in (("1929~59", 1929, 1959), ("1960~92", 1960, 1992), ("1993~2025", 1993, 2025), ("전체", 1929, 2025)):
        x = r.loc[a:b]
        t = pd.Series(term(x.index.values), x.index)
        o = {"기간": nm, **{f"{k}년차": f"{x[t == k].mean():+.1f} ({(x[t == k] > 0).mean() * 100:.0f}%)" for k in (1, 2, 3, 4)}}
        odd = x.index % 2 == 1
        o["홀-짝"] = f"{x[odd].mean() - x[~odd].mean():+.1f} (t {tt(x[odd], x[~odd]):+.1f})"
        o["3년차-나머지"] = f"{x[t == 3].mean() - x[t != 3].mean():+.1f} (t {tt(x[t == 3], x[t != 3]):+.1f})"
        o["1년차-나머지"] = f"{x[t == 1].mean() - x[t != 1].mean():+.1f} (t {tt(x[t == 1], x[t != 1]):+.1f})"
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))
    q = sp.resample("QE").last().pct_change().dropna() * 100
    sweet = pd.Series([(term(i.year) == 2 and i.quarter == 4) or (term(i.year) == 3 and i.quarter <= 2) for i in q.index], q.index)
    for nm, a, b in (("1930~59", "1930", "1959"), ("1960~92", "1960", "1992"), ("1993~2025", "1993", "2025")):
        x, s = q.loc[a:b], sweet.loc[a:b]
        print(f"   중간선거 4분기~다음 해 2분기 (지금 구간) {nm}: 분기 {x[s].mean():+.1f}% (상승 {(x[s] > 0).mean() * 100:.0f}%) vs 다른 분기 {x[~s].mean():+.1f}% t {tt(x[s], x[~s]):+.1f}")
    print("   3년차 해별:", {int(y): round(v) for y, v in r.items() if term(y) == 3})

    fed, mac = pickle.load(open("data/bt/flow_fed.pkl", "rb")), pickle.load(open("data/bt/macro.pkl", "rb"))
    m2 = fed["m2"].astype(float)
    m2y = (m2.groupby(m2.index.year).last().pct_change() * 100).dropna().loc[:2025]
    cpi = mac["cpi"]
    cy = (cpi.groupby(cpi.index.year).last().pct_change() * 100).dropna().loc[:2025]
    L = pd.DataFrame({"M2 증가%": m2y, "실질 M2 증가%": m2y - cy})
    gdp = d["gdp"] / 1e0
    L["정부 부채 증가/GDP%"] = (d["debt"].diff() / gdp * 100)
    nf = mac["nfci"]["NFCI"]
    L["금융여건 완화(-NFCI 변화)"] = -(nf.groupby(nf.index.year).last().diff())
    net = (fed["assets"] - fed["tga"] - fed["rrp"])
    L["연준 순유동성 변화%"] = net.groupby(net.index.year).last().pct_change() * 100
    tn = ix["TNX"]["Close"].astype(float)
    L["10년 금리 변화(내림=완화)"] = -tn.groupby(tn.index.year).last().diff()
    L = L.loc[1960:2025]
    print("\n### 2. 유동성은 홀수해에 늘었나")
    rows = []
    for c in L:
        for nm, a, b in (("전체", 1960, 2025), ("1993~", 1993, 2025)):
            x = L[c].loc[a:b].dropna()
            t, odd = term(x.index.values), x.index % 2 == 1
            rows.append({"지표": c, "기간": f"{nm} [{len(x)}]", **{f"{k}년차": round(x[t == k].mean(), 2) for k in (1, 2, 3, 4)},
                         "홀-짝 t": round(tt(x[odd], x[~odd]), 1), "3년차 t": round(tt(x[t == 3], x[t != 3]), 1)})
    print(pd.DataFrame(rows).to_string(index=False))
    X = L[["실질 M2 증가%", "정부 부채 증가/GDP%", "금융여건 완화(-NFCI 변화)"]].copy()
    odd = pd.Series((X.index % 2 == 1).astype(float), X.index, name="홀수해")
    b0, t0, r0, n0 = ols(r.reindex(X.dropna().index), odd.to_frame())
    b1, t1, r1, n1 = ols(r.reindex(X.index), pd.concat([odd, X], axis=1))
    print(f"   연수익 ~ 홀수해: {b0.iloc[0]:+.1f}%p (t {t0.iloc[0]:+.1f}) → 유동성 3개 통제 후 {b1['홀수해']:+.1f}%p (t {t1['홀수해']:+.1f}), n={n1}. 유동성 계수 t:", t1.drop("홀수해").round(1).to_dict())

    print("\n### 3. 한국")
    k = yr(ks).loc[1981:] if ks.index[0].year < 1981 else yr(ks)
    j = pd.DataFrame({"ks": k, "sp": r}).dropna()
    j["홀수해"] = (j.index % 2 == 1).astype(float)
    for nm, y in (("코스피", j["ks"]), ("코스닥", yr(kq))):
        z = pd.DataFrame({"y": y, "sp": r, "홀수해": pd.Series({i: float(i % 2 == 1) for i in y.index})}).dropna()
        a, ta, _, n = ols(z["y"], z[["홀수해"]])
        c, tc, _, _ = ols(z["y"], z[["홀수해", "sp"]])
        print(f"   {nm} {z.index[0]}~2025 [{n}년]: 홀-짝 {a.iloc[0]:+.1f}%p (t {ta.iloc[0]:+.1f}) → 미국 주가 통제 후 {c['홀수해']:+.1f}%p (t {tc['홀수해']:+.1f})")
    ev = lambda c, ds, a, b: [np.log(c.iloc[i + b] / c.iloc[i + a]) * 100 for i in (c.index.searchsorted(pd.Timestamp(x)) for x in ds) if i + a >= 0 and i + b < len(c)]
    allw = lambda c, w: np.log(c / c.shift(w)).mean() * 100
    rows = []
    for nm, ds in (("대선", KR_PRES), ("총선", KR_GEN), ("지방선거", KR_LOC)):
        o = {"한국 선거": nm}
        for wn, a, b in (("전 1년", -250, 0), ("후 6개월", 0, 125), ("후 1년", 0, 250)):
            e = ev(ks, ds, a, b)
            w = b - a
            o[wn] = f"{np.mean(e):+.1f}% (평소 {allw(ks, w):+.1f}, 상승 {sum(v > 0 for v in e)}/{len(e)})"
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))
    km = d["kr_m2"].loc[1987:]
    kc = d["kr_cpi"]
    P, G = {int(x[:4]) for x in KR_PRES}, {int(x[:4]) for x in KR_GEN}
    A = {int(x[:4]) for x in KR_PRES + KR_GEN + KR_LOC}
    trend = km - km.rolling(5, center=True, min_periods=3).mean()       # 장기 하락 추세 제거
    f = lambda s: trend[trend.index.isin(s)]
    print(f"   한국 통화량 증가율(추세 제거, {km.index[0]}~{km.index[-1]}): 선거 있는 해 {f(A).mean():+.2f}%p vs 없는 해 {trend[~trend.index.isin(A)].mean():+.2f}%p (t {tt(f(A), trend[~trend.index.isin(A)]):+.1f}) | 대선 해 {f(P).mean():+.2f} | 총선 해 {f(G).mean():+.2f} | 홀수해 {trend[trend.index % 2 == 1].mean():+.2f} 짝수해 {trend[trend.index % 2 == 0].mean():+.2f}")
    print("   홀수해에 있었던 한국 대선:", [x[:4] for x in KR_PRES if int(x[:4]) % 2], "/ 짝수해:", [x[:4] for x in KR_PRES if not int(x[:4]) % 2], "총선·지방선거는 1995 말고 모두 짝수해")

    print("\n### 4. 최근엔 연준보다 정책인가")
    m = lambda s: s.resample("ME").last()
    ret = m(sp).pct_change() * 100
    fv = ix["TNX"]["Close"].astype(float)
    dy = m(fv).diff()
    cat = d.get("cat")
    if cat is not None:
        cat = cat[pd.to_numeric(cat.iloc[:, 0], errors="coerce").notna()].copy()
        cat.index = pd.to_datetime(dict(year=cat.iloc[:, 0].astype(int), month=cat.iloc[:, 1].astype(int), day=1)) + pd.offsets.MonthEnd(0)
        names = {re.sub(r"^\s*\d+\.\s*", "", str(c)).strip(): c for c in cat.columns[2:]}
        lg = {n: np.log(pd.to_numeric(cat[c], errors="coerce").clip(lower=1)).diff() for n, c in names.items()}
        print("   범주:", list(names))
        mon = next(v for n, v in lg.items() if n.lower().startswith("monetary"))
        pol = {n: v for n, v in lg.items() if re.search(r"trade|fiscal|tax", n, re.I)}
        rows = []
        for nm, a, b in (("1985~2007", "1985", "2007"), ("2008~2016", "2008", "2016"), ("2017~2024", "2017", "2024"), ("2017~지금", "2017", "2026")):
            Z = pd.concat([dy.rename("금리"), mon.rename("통화정책 뉴스"), *[v.rename(n) for n, v in pol.items()]], axis=1).loc[a:b]
            y = ret.loc[a:b]
            full = ols(y, Z)
            fedc, polc = ["금리", "통화정책 뉴스"], list(pol)
            rows.append({"기간": nm, "n": full[3], "전체 R2": round(full[2], 2), "연준(금리+통화뉴스) 빼면 R2 감소": round(full[2] - ols(y, Z[polc].where(Z.notna().all(axis=1)))[2], 3),
                         "정책(무역·재정·세금) 빼면 R2 감소": round(full[2] - ols(y, Z[fedc].where(Z.notna().all(axis=1)))[2], 3), **{f"t {n[:14]}": round(v, 1) for n, v in full[1].items()}})
        print(pd.DataFrame(rows).to_string(index=False))
    dr = sp.pct_change().dropna() * 100
    fd = [x for x in d["fomc"] if x in dr.index]
    e = np.log(d["epu"].clip(lower=5))
    es = (e - e.rolling(30).mean()).reindex(dr.index)
    rows = []
    for nm, a, b in (("1997~2007", "1997", "2007"), ("2008~2016", "2008", "2016"), ("2017~2024", "2017", "2024"), ("2025~", "2025", "2026")):
        x = dr.loc[a:b]
        isf = x.index.isin(fd)
        hi = es.loc[a:b] > es.loc[a:b].quantile(0.95)
        big = x.abs().nlargest(20).index
        near = lambda S: sum(any(abs((g - s).days) <= 1 for s in S) for g in big)
        rows.append({"기간": nm, "FOMC 날 수": int(isf.sum()), "FOMC날 변동/평소": round((x[isf] ** 2).mean() / (x[~isf] ** 2).mean(), 2), "정책불확실성 급등일 변동/평소": round((x[hi.values] ** 2).mean() / (x[~hi.values] ** 2).mean(), 2),
                     "큰 변동 20일 중 FOMC ±1일": near([s for s in fd if a <= str(s)[:4] <= b])})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n### 5. 규칙: 2배의 '추가 한 배' 가 돈이 됐나 (200일선 위인 날, 지수 - 단기금리 - 보수 1%, 연율 %)")
    import yfinance as yf
    rf = (yf.download("^IRX", start="1960-01-01", progress=False, multi_level_index=False)["Close"] / 100 / 252).reindex(sp.index).ffill().fillna(0.025 / 252)
    div = 0.02 / 252
    up = (sp > sp.rolling(200).mean()).shift(1).fillna(False).astype(bool)
    ex = (sp.pct_change() + div - rf - 0.01 / 252).where(up)
    T = pd.Series(term(sp.index.year.values), sp.index)
    rows = []
    for nm, a, b in (("1929~59", "1929", "1959"), ("1960~92", "1960", "1992"), ("1993~2004", "1993", "2004"), ("2005~26", "2005", "2026"), ("전체", "1929", "2026")):
        x, t = ex.loc[a:b].dropna(), T.loc[a:b]
        t = t.reindex(x.index)
        mo = lambda s: s.groupby(s.index.to_period("M")).sum() * 100
        o = {"기간": nm, **{f"{k}년차": f"{x[t == k].mean() * 25200:+.1f}" for k in (1, 2, 3, 4)}}
        o["3년차-나머지 t"] = round(tt(mo(x[t == 3]), mo(x[t != 3])), 1)
        o["홀-짝 t"] = round(tt(mo(x[t % 2 == 1]), mo(x[t % 2 == 0])), 1)
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))
    kt = kq.pct_change()
    se = kt[kt.index.month.isin([11, 12, 1, 2, 3, 4])]
    o = {k: round(((1 + v).prod() - 1) * 100) for k, v in se.groupby(se.index.year)}
    print("   코스닥 1~4월+11~12월 연도별 %:", o)
    print("\n### 지금: M2 전년비", round((m2.iloc[-1] / m2.iloc[-13] - 1) * 100, 1), "% (물가", round((cpi.iloc[-1] / cpi.iloc[-13] - 1) * 100, 1), "%), NFCI", round(nf.iloc[-1], 2), str(nf.index[-1])[:10],
          "순유동성 1년", round((net.iloc[-1] / net.iloc[-53] - 1) * 100, 1), "%, 10년 금리 1년", round(tn.iloc[-1] - tn.iloc[-253], 2), "%p")
    y3 = [y for y in r.index if term(y) == 3 and y >= 1960]
    print("   3년차 해: 전년말 대비 실질 M2 / 10년금리 변화 / 주가:", {int(y): (round(L.at[y, "실질 M2 증가%"], 1), round(-L.at[y, "10년 금리 변화(내림=완화)"], 1) if pd.notna(L.at[y, "10년 금리 변화(내림=완화)"]) else None, round(r[y])) for y in y3})


if __name__ == "__main__":
    main()
