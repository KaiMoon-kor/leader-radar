"""flow_study 후보의 견고성 + 계좌 효과. python flow_test.py [US|KR]

1) 문턱 바꾸기: 후보 국면의 문턱·기간을 바꿔도 같은 방향인지 (월 단위 t)
2) 주도주 계좌: 후보 국면에 신규 매수 중단 -> 구간별 연수익 (MDD)
"""
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_rules as R
import flow_data as FD
import flow_study as FS
import macro_study as S

pd.set_option("display.width", 260)


def month_t(t, bad):
    d = pd.DataFrame({"mo": t["sig_date"].dt.to_period("M"), "R": t["R_E5"].values, "bad": bad.values}).dropna()
    g = d.groupby("mo").agg(R=("R", "mean"), bad=("bad", "max"))
    b, gg = g.loc[g["bad"] == 1, "R"], g.loc[g["bad"] == 0, "R"]
    return S.welch_t(b, gg), len(b), b.mean() - gg.mean()


def grid(t, f, m, label):
    rows = []
    sd = t["sig_date"]
    at = lambda s: s.reindex(sd).set_axis(t.index)   # noqa: E731
    y = FD.yahoo()
    cal = f.index
    l1 = lambda s: s.reindex(cal.union(s.index)).ffill().reindex(cal).shift(1)   # noqa: E731
    es = l1(y["EEM"]) / l1(y["SPY"])
    b = FD.breadth(m).reindex(cal).shift(1)
    cand = {}
    for w in (63, 126, 252):
        for th in (-0.05, -0.10, -0.15):
            x = es / es.shift(w) - 1
            cand[f"신흥국 약세 {w}일 {th:+.0%}"] = (x < th).astype(float).where(x.notna())
    for w in (10, 20, 40):
        for th in (-0.10, -0.15, -0.20):
            x = b["above200"] - b["above200"].shift(w)
            cand[f"시장 폭 악화 {w}일 {th * 100:+.0f}%p"] = (x < th).astype(float).where(x.notna())
    for w in (63, 126):
        x = f["netliq_chg13w"] if w == 63 else f["netliq_chg26w"]
        cand[f"순유동성 {w}일 감소"] = (x < 0).astype(float).where(x.notna())
    for k, s in cand.items():
        bad = at(s)
        r = {"조건": k, "나쁨 비중%": round(bad.mean() * 100)}
        for pn, lo, hi in S.TP[m]:
            sel = (sd >= lo) & (sd <= f"{hi}-12-31")
            tt, n, dd = month_t(t[sel], bad[sel])
            r[pn] = f"{dd:+.2f} t{tt:+.1f} ({n})" if n >= 3 else "-"
        tt, n, dd = month_t(t, bad)
        r["전체"] = f"{dd:+.2f} t{tt:+.1f} ({n}개월)"
        rows.append(r)
    print(f"\n### {label}: 문턱 바꾸기 (나쁨−나머지 월 평균R 차이, 월단위 t, 나쁜 달 수)")
    print(pd.DataFrame(rows).to_string(index=False))
    return cand


def account(t, st, m, label, names):
    import bt3_data as B3
    prices = B3.kr_full() if m == "KR" else B3.us_full()
    ic = bt3._index_close(m)
    S_ = st.reindex(t["sig_date"]).set_axis(t.index)
    variants = {"현재 규칙": t}
    for k in names:
        variants[f"{k} 때 매수 중단"] = t[S_[k] != 1]
    rows = []
    for nm, x in variants.items():
        eq = bt3.portfolio(m, x, prices, ic)
        r = {"규칙": nm, "거래": len(x)}
        for pn, lo, hi in S.TP[m]:
            e = eq.loc[lo:f"{hi}-12-31"]
            if len(e) > 50:
                mm = bt3.metrics(e)
                r[pn] = f"{mm['연수익%']:.1f}% ({mm['MDD%']:.0f}%) {mm['샤프']:.2f}"
        rows.append(r)
    print(f"\n### {label}: 주도주 계좌 (1% 리스크)  칸 = 연수익 (MDD) 샤프")
    print(pd.DataFrame(rows).to_string(index=False))


def main(markets):
    for m in markets:
        f = FS.daily(m)
        st = FS.flow_states(f)
        t = R.load(m)
        b = t[t["base"]] if m == "US" else t[t["base"] & ~t["spac"]]
        rule = b[(b["rr_unc"] >= 3) & (b["regime"] == 1) & (b["cz"] >= 1.77)] if m == "US" else b[b["last_contr"] <= 8]
        grid(rule, f, m, f"{m} 현재 규칙")
        grid(b, f, m, f"{m} 기본 셋업")
        names = [k for k in ("신흥국 약세", "시장 폭 악화", "순유동성 감소", "원화 급약세", "외국인 이탈", "외국인 급이탈") if k in st]
        account(rule, st, m, m, names)


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in ("US", "KR")] or ["US", "KR"])
