"""macro_study 후보 국면의 견고성 검정 + 계좌 단위 효과. python macro_test.py

1) 월 단위 검정: 같은 달 신호들은 서로 얽혀 있으니 '신호 월 평균 R' 을 표본 하나로 본다.
2) 주도주 계좌: 나쁜 국면에 신규 매수 중단 / 리스크 절반 -> 연수익·MDD (bt3.portfolio).
3) 지수: 200일선 규칙(아래면 현금)에 거시 조건을 더하거나 바꿨을 때 구간별 연수익·MDD·샤프.
   현금 수익: 미국 3개월물(^IRX), 한국은 0% (보수적). 지수는 가격지수(배당 제외).
"""
import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import bt3_rules as R
import macro_data as M
import macro_study as S

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
CANDS = ["고물가 상승", "경기침체(Sahm)", "유가 급등", "달러 강세", "원화 약세", "장기금리 급등", "급격한 금리인상"]


def monthly_test(t, st, m, label):
    S_ = st.reindex(t["sig_date"]).set_axis(t.index)
    rows = []
    for k in CANDS:
        d = pd.DataFrame({"mo": t["sig_date"].dt.to_period("M"), "R": t["R_E5"], "bad": S_[k]}).dropna()
        g = d.groupby("mo").agg(R=("R", "mean"), bad=("bad", "max"), n=("R", "size"))
        r = {"국면": k}
        for pn, lo, hi in S.TP[m]:
            x = g.loc[pd.Period(lo, "M"):pd.Period(f"{hi}-12", "M")]
            b, gg = x.loc[x["bad"] == 1, "R"], x.loc[x["bad"] == 0, "R"]
            r[pn] = f"{b.mean():+.2f}/{gg.mean():+.2f} ({len(b)}개월)" if len(b) >= 3 else f"- ({len(b)})"
        b, gg = g.loc[g["bad"] == 1, "R"], g.loc[g["bad"] == 0, "R"]
        r["월단위 t"] = round(S.welch_t(b, gg), 1)
        rows.append(r)
    print(f"\n### {label}: 신호 월 평균R (나쁜 국면 / 나머지)")
    print(pd.DataFrame(rows).to_string(index=False))


def radar_portfolio(t, st, m, prices, ic, label):
    S_ = st.reindex(t["sig_date"]).set_axis(t.index)
    rows = []
    variants = {"현재 규칙": t}
    for k in ["고물가 상승", "경기침체(Sahm)", "유가 급등", "달러 강세"]:
        variants[f"{k} 때 매수 중단"] = t[S_[k] != 1]
    for nm, x in variants.items():
        eq = bt3.portfolio(m, x, prices, ic)
        r = {"규칙": nm, "거래": len(x)}
        for pn, lo, hi in S.TP[m]:
            e = eq.loc[lo:f"{hi}-12-31"]
            if len(e) > 50:
                mm = bt3.metrics(e)
                r[pn] = f"{mm['연수익%']:.1f}% ({mm['MDD%']:.0f}%)"
        mm = bt3.metrics(eq.loc[S.TP[m][1][1]:])
        r["후반 2구간 연%"], r["MDD%"], r["샤프"] = mm["연수익%"], mm["MDD%"], mm["샤프"]
        rows.append(r)
    print(f"\n### {label}: 주도주 계좌 (1% 리스크, 남는 돈 현금 0%)  칸 = 연수익 (MDD)")
    print(pd.DataFrame(rows).to_string(index=False))


def index_timing(ic, st, f, m):
    c = ic.astype(float)
    cal = c.index
    r = c.pct_change().fillna(0)
    cash = (M.collect()["yahoo"]["^IRX"].reindex(cal).ffill() / 100 / 252).fillna(0) if m == "US" else pd.Series(0.0, index=cal)
    above = (c > c.rolling(200).mean()).shift(1).fillna(True)
    stv = st.reindex(cal).shift(1)
    infl = stv["고물가 상승"] == 1
    sahm = stv["경기침체(Sahm)"] == 1
    cli = "한국 경기 회복" if m == "KR" else "미국 경기 회복"
    rec = stv[cli] == 1
    rules = {
        "지수 보유": pd.Series(True, index=cal),
        "200일선 (현재 방식)": above,
        "200일선 + 고물가 상승이면 현금": above & ~infl,
        "200일선 + Sahm 이면 현금": above & ~sahm,
        "200일선 아래라도 경기 회복이면 보유 (CLI·수정치)": above | rec,
        "고물가 상승이면 현금 (200일선 없이)": ~infl,
    }
    rows = []
    for nm, w in rules.items():
        w = w.astype(float)
        dr = w * r + (1 - w) * cash
        eq = (1 + dr).cumprod()
        x = {"규칙": nm, "투자 비중%": round(w.loc[S.TP[m][0][1]:].mean() * 100)}
        for pn, lo, hi in S.TP[m]:
            e = eq.loc[lo:f"{hi}-12-31"]
            mm = bt3.metrics(e)
            x[pn] = f"{mm['연수익%']:.1f}% ({mm['MDD%']:.0f}%) {mm['샤프']:.2f}"
        rows.append(x)
    nm = "S&P500" if m == "US" else "코스피"
    print(f"\n### {nm} 지수 타이밍  칸 = 연수익 (MDD) 샤프, 하루 늦게 매매, 현금={'3개월물' if m == 'US' else '0%'}")
    print(pd.DataFrame(rows).to_string(index=False))
    # 고물가 국면이 어느 때였는지
    spans = infl.astype(int).diff().fillna(0)
    starts = list(spans[spans == 1].index.strftime("%Y-%m"))
    print("고물가 상승 국면 시작:", ", ".join(starts[-12:]))


def main():
    f = M.macro_daily()
    st = S.states(f)
    for m in ("US", "KR"):
        t = R.load(m)
        b = t[t["base"]] if m == "US" else t[t["base"] & ~t["spac"]]
        rule = b[(b["rr_unc"] >= 3) & (b["regime"] == 1) & (b["cz"] >= 1.77)] if m == "US" else b[b["last_contr"] <= 8]
        monthly_test(rule, st, m, f"{m} 현재 규칙 거래")
        monthly_test(b, st, m, f"{m} 기본 셋업 전체")
        prices = B3.us_full() if m == "US" else B3.kr_full()
        ic = bt3._index_close(m)
        radar_portfolio(rule.sort_values(["entry_date", "rs"], ascending=[True, False]), st, m, prices, ic, m)
        index_timing(ic, st, f, m)


if __name__ == "__main__":
    main()
