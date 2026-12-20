"""코스닥 짝수해(미국 중간선거·대선 = 한국 지방선거·총선) vs 홀수해 검증 + 전반/후반 안정성 + 전략 비교."""
import numpy as np
import pandas as pd
import FinanceDataReader as fdr

rng = np.random.default_rng(1)
pd.set_option("display.width", 200)
for name, code, start in (("코스닥", "KQ11", "1996-07-01"), ("코스피", "KS11", "1990-01-01")):
    c = fdr.DataReader(code, start)["Close"].dropna()
    y = c.resample("YE").last().pct_change()
    y.index = y.index.year
    y = y.loc[1997:2025]
    even = (y.index % 2 == 0)
    obs = y[even].mean() - y[~even].mean()
    perm = np.array([y[m].mean() - y[~m].mean() for m in (rng.permutation(even) for _ in range(20000))])
    print(f"\n== {name} 1997~2025: 짝수해 {even.sum()}년 평균 {y[even].mean():.1%} 중앙 {y[even].median():.1%} 상승 {(y[even] > 0).mean():.0%}"
          f" | 홀수해 {(~even).sum()}년 평균 {y[~even].mean():.1%} 중앙 {y[~even].median():.1%} 상승 {(y[~even] > 0).mean():.0%}"
          f" | p={np.mean(np.abs(perm) >= abs(obs)):.4f}")
    for a, b in ((1997, 2010), (2011, 2025)):
        s = y.loc[a:b]
        e = s.index % 2 == 0
        print(f"   {a}~{b}: 짝수 중앙 {s[e].median():.1%} 상승 {(s[e] > 0).mean():.0%} / 홀수 중앙 {s[~e].median():.1%} 상승 {(s[~e] > 0).mean():.0%}")
    # 짝수해 안에서 언제 빠지나: 분기별
    q = c.resample("QE").last().pct_change()
    q = q.loc["1997":"2025"]
    qq = pd.DataFrame({"r": q.values, "짝수": q.index.year % 2 == 0, "분기": q.index.quarter})
    print("   분기별 평균 (짝수해 / 홀수해):")
    print(qq.pivot_table(index="분기", columns="짝수", values="r", aggfunc="mean").rename(columns={True: "짝수해", False: "홀수해"}).round(3).to_string())

    # 전략: 일별, 전날 기준
    ir = c.pct_change().fillna(0).loc["1997":]
    cc = c.loc["1997":]
    a200 = (c > c.rolling(200).mean()).shift(1).reindex(ir.index).astype(bool)
    yrs = ir.index.year
    mth = ir.index.month
    W = {"1배 보유": np.ones(len(ir)),
         "200일선 아래 현금": a200.values.astype(float),
         "짝수해 현금 / 홀수해 보유": (yrs % 2 == 1).astype(float),
         "짝수해 1~9월만 현금 (10월부터 보유)": (~((yrs % 2 == 0) & (mth <= 9))).astype(float),
         "200일선 + 짝수해 1~9월 현금": (a200.values & ~((yrs % 2 == 0) & (mth <= 9))).astype(float)}
    for k, w in W.items():
        w = pd.Series(w, index=ir.index)
        r = w * ir + (1 - w) * 0.025 / 252 - w.diff().abs().fillna(0) * 0.001
        for a, b in (("1997", "2010"), ("2011", "2025"), ("1997", "2026")):
            e = (1 + r.loc[a:b]).cumprod()
            n = (e.index[-1] - e.index[0]).days / 365.25
            sh = r.loc[a:b].mean() * 252 / (r.loc[a:b].std() * np.sqrt(252))
            print(f"   {k:28s} {a}~{b[:4]}: 연 {e.iloc[-1] ** (1 / n) - 1:6.1%}  최대낙폭 {(e / e.cummax() - 1).min():6.1%}  샤프 {sh:5.2f}")
