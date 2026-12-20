"""한국 지수 코스피 vs 코스닥 분리 분석.
1) 타이밍/레버리지 규칙을 지수별로 비교 (가격지수, 배당 제외 → 코스피는 연 1.5~2% 과소)
2) 연도별 등락 + 선거 주기 (미국 대통령 임기 연차, 미국 중간선거, 한국 대선·총선·지방선거)
3) 월별 계절성 (연말 대주주 양도세 매도 / 1월 효과)
유의성: 그룹 평균 차이를 연도 섞기(순열) 1만 번으로 검정.
"""
import numpy as np
import pandas as pd
import FinanceDataReader as fdr

pd.set_option("display.width", 220)
rng = np.random.default_rng(0)
IDX = {"코스피": fdr.DataReader("KS11", "1990-01-01")["Close"], "코스닥": fdr.DataReader("KQ11", "1996-07-01")["Close"]}
CASH = 0.025 / 252
PER = [("1997~2004", "1997", "2004-12"), ("2005~2014", "2005", "2014-12"), ("2015~2024", "2015", "2024-12"), ("2025~", "2025", "2100")]


def metrics(e):
    r = e.pct_change().dropna()
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    vol = r.std() * np.sqrt(252)
    return {"CAGR": (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, "MDD": (e / e.cummax() - 1).min(), "샤프": r.mean() * 252 / vol}


# ---------- 1) 타이밍/레버리지
rows = []
for name, c in IDX.items():
    c = c.dropna()
    ir = c.pct_change().fillna(0)
    two = 2 * ir - 0.01 / 252
    a200 = (c > c.rolling(200).mean()).shift(1).fillna(False)
    me = c.resample("ME").last()
    m10 = (me > me.rolling(10).mean()).reindex(c.index, method="ffill").shift(1).fillna(False)

    def eq(wi, w2=0.0):
        wi, w2 = pd.Series(wi, index=c.index).astype(float), pd.Series(w2, index=c.index).astype(float)
        r = wi * ir + w2 * two + (1 - wi - w2) * CASH - (wi.diff().abs() + w2.diff().abs()).fillna(0) * 0.001
        return (1 + r).cumprod()

    S = {"1배 보유": eq(1.0), "2배 보유": eq(0, 1.0), "1배, 200일선 아래 현금": eq(a200.astype(float)),
         "1배, 10개월선 아래 현금": eq(m10.astype(float)),
         "2배 위 / 1배 아래": eq(np.where(a200, 0, 1), a200.astype(float)),
         "2배 위 / 현금 아래": eq(0, a200.astype(float))}
    for k, e in S.items():
        for p, a, b in PER:
            x = e.loc[a:b]
            if len(x) > 200:
                rows.append({"지수": name, "방법": k, "구간": p, **{kk: round(v, 3) for kk, v in metrics(x / x.iloc[0]).items()}})
R = pd.DataFrame(rows)
R.to_csv("results/backtest/kr_split_timing.csv", index=False, encoding="utf-8-sig")
print("=== 1) 타이밍/레버리지 (가격지수)")
print(R.pivot_table(index=["지수", "방법"], columns="구간", values=["CAGR", "MDD", "샤프"]).round(2).to_string())

# ---------- 2) 연도별 + 선거 주기
KR_PRES = {1997, 2002, 2007, 2012, 2017, 2022, 2025}
KR_GEN = {2000, 2004, 2008, 2012, 2016, 2020, 2024}
KR_LOCAL = {1998, 2002, 2006, 2010, 2014, 2018, 2022, 2026}
yr = pd.DataFrame({k: v.resample("YE").last().pct_change() for k, v in IDX.items()})
yr.index = yr.index.year
yr = yr.loc[1997:2026]
yr["코스닥-코스피"] = yr["코스닥"] - yr["코스피"]
yr["미국임기연차"] = ((yr.index - 2001) % 4) + 1          # 2001=1년차, 2002=2(중간선거), 2003=3, 2004=4(대선)
yr["한국대선"] = yr.index.isin(KR_PRES)
yr["한국총선"] = yr.index.isin(KR_GEN)
yr["한국지방선거"] = yr.index.isin(KR_LOCAL)
yr["한국선거있음"] = yr["한국대선"] | yr["한국총선"] | yr["한국지방선거"]
yr.to_csv("results/backtest/kr_yearly.csv", encoding="utf-8-sig")
print("\n=== 2) 연도별 수익률")
print(yr.round(3).to_string())


def perm_p(vals, mask, n=10000):
    vals, mask = np.asarray(vals, float), np.asarray(mask, bool)
    obs = vals[mask].mean() - vals[~mask].mean()
    cnt = 0
    for _ in range(n):
        m = rng.permutation(mask)
        cnt += abs(vals[m].mean() - vals[~m].mean()) >= abs(obs)
    return obs, cnt / n


full = yr.loc[:2025]   # 2026 은 진행 중이라 제외
out = []
for col in ("코스닥", "코스피", "코스닥-코스피"):
    v = full[col].dropna()
    f = full.loc[v.index]
    for g in (1, 2, 3, 4):
        m = f["미국임기연차"] == g
        d, p = perm_p(v, m)
        out.append({"지수": col, "조건": f"미국 임기 {g}년차" + (" (중간선거)" if g == 2 else " (대선)" if g == 4 else ""),
                    "해당 연수": int(m.sum()), "평균": v[m].mean(), "중앙값": v[m].median(), "상승 비율": (v[m] > 0).mean(),
                    "나머지 평균": v[~m].mean(), "p값": p})
    for k in ("한국대선", "한국총선", "한국지방선거", "한국선거있음"):
        m = f[k]
        d, p = perm_p(v, m)
        out.append({"지수": col, "조건": k, "해당 연수": int(m.sum()), "평균": v[m].mean(), "중앙값": v[m].median(),
                    "상승 비율": (v[m] > 0).mean(), "나머지 평균": v[~m].mean(), "p값": p})
O = pd.DataFrame(out)
O.to_csv("results/backtest/kr_election.csv", index=False, encoding="utf-8-sig")
print("\n=== 선거 주기 (1997~2025, p값 < 0.05 면 우연일 가능성 낮음)")
print(O.round(3).to_string(index=False))

# 1999~2000 닷컴 버블 제외 민감도
f2 = full.drop([1999, 2000])
print("\n닷컴(1999·2000) 제외 시 코스닥 미국 임기 연차별 평균/중앙값:")
print(f2.groupby("미국임기연차")["코스닥"].agg(["count", "mean", "median"]).round(3).to_string())

# ---------- 3) 월별 계절성
mo = pd.DataFrame({k: v.resample("ME").last().pct_change() for k, v in IDX.items()}).loc["1997":"2026-10"]
mo["월"] = mo.index.month
ms = []
for col in ("코스닥", "코스피"):
    for mth in range(1, 13):
        m = (mo["월"] == mth).values
        v = mo[col].values
        ok = ~np.isnan(v)
        d, p = perm_p(v[ok], m[ok], 5000)
        ms.append({"지수": col, "월": mth, "평균": v[ok][m[ok]].mean(), "중앙값": np.median(v[ok][m[ok]]),
                   "상승 비율": (v[ok][m[ok]] > 0).mean(), "p값": p})
M = pd.DataFrame(ms)
M.to_csv("results/backtest/kr_monthly.csv", index=False, encoding="utf-8-sig")
print("\n=== 3) 월별 (1997~2026.10)")
print(M.pivot_table(index="월", columns="지수", values=["평균", "상승 비율", "p값"]).round(3).to_string())
