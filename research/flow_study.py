"""돈의 흐름 ↔ 주도주 레이더·지수 성과. python flow_study.py [US|KR]

macro_study 와 같은 규칙: 국면 문턱은 결과를 보기 전에 둥근 숫자로 고정, 세 구간 모두 같은 방향이어야 후보,
같은 달 신호는 묶어서(월 단위) 다시 검정. 지표 값은 하루 늦춰서 신호일에 알 수 있었던 값만.

종목 수급(거래별):
  ud50   최근 50일 상승일 거래량 합 ÷ 하락일 거래량 합 (오닐 U/D). 1 이상 = 매집 우위
  dvr    20일 평균 거래대금 ÷ 200일 평균 (돈이 몰리는 중인지)
  f60    (한국) 외국인 보유율 60일 변화 %p
"""
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_rules as R
import flow_data as FD
import macro_study as S
import macro_test as MT

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 40)

FLOW_STATES = {
    "순유동성 감소": (lambda f: f["netliq_chg13w"] < 0, "연준 총자산−TGA−RRP 13주 감소 (2003~)"),
    "순유동성 급감": (lambda f: f["netliq_chg13w"] < -0.05, "13주 −5% 초과 감소"),
    "M2 감소": (lambda f: f["m2_yoy"] < 0, "M2 전년비 마이너스"),
    "M2 둔화": (lambda f: f["m2_yoy"] < 0.03, "M2 전년비 3% 미만"),
    "신용 위험회피": (lambda f: f["hy_mom3"] < 0, "하이일드/국채 3개월 하락 (1992~)"),
    "신용 경색": (lambda f: f["hy_dd"] < -0.05, "하이일드/국채 1년 고점 −5% 아래"),
    "구리/금 급락": (lambda f: f["cu_au_mom3"] < -0.1, "구리/금 3개월 −10% (2001~)"),
    "주식<채권": (lambda f: f["stk_bond_mom6"] < 0, "S&P500/국채 6개월 하락"),
    "신흥국 약세": (lambda f: f["em_us_mom6"] < -0.1, "EEM/SPY 6개월 −10% (2004~)"),
    "원화 급약세": (lambda f: f["krw_mom3"] > 0.05, "원/달러 3개월 +5% (2004~)"),
    "시장 폭 약함": (lambda f: f["above200"] < 0.4, "200일선 위 종목 40% 미만"),
    "좁은 상승": (lambda f: (f["idx_above200"] == 1) & (f["above200"] < 0.5), "지수는 200일선 위, 종목은 절반 미만"),
    "신저가 우위": (lambda f: f["nhnl10"] < 0, "52주 신고가−신저가 10일 평균 < 0"),
    "시장 폭 악화": (lambda f: f["above200_chg20"] < -0.15, "200일선 위 비율 20일 −15%p"),
    "대형주 쏠림": (lambda f: f["ew_rel_mom6"] < -0.05, "동일가중/지수 6개월 −5%"),
    "외국인 이탈": (lambda f: f["fchg60"] < 0, "(한국) 외국인 보유율 60일 하락 (1997~)"),
    "외국인 급이탈": (lambda f: f["fchg20"] < -0.3, "(한국) 20일 −0.3%p"),
}
SRC = {"순유동성 감소": "netliq_chg13w", "순유동성 급감": "netliq_chg13w", "M2 감소": "m2_yoy", "M2 둔화": "m2_yoy",
       "신용 위험회피": "hy_mom3", "신용 경색": "hy_dd", "구리/금 급락": "cu_au_mom3", "주식<채권": "stk_bond_mom6",
       "신흥국 약세": "em_us_mom6", "원화 급약세": "krw_mom3", "시장 폭 약함": "above200", "좁은 상승": "above200",
       "신저가 우위": "nhnl10", "시장 폭 악화": "above200_chg20", "대형주 쏠림": "ew_rel_mom6",
       "외국인 이탈": "fchg60", "외국인 급이탈": "fchg20"}


def flow_states(f):
    out = {}
    for k, (fn, _) in FLOW_STATES.items():
        if SRC[k] not in f:
            continue
        s = fn(f).astype(float)
        s[f[SRC[k]].isna()] = np.nan
        out[k] = s
    return pd.DataFrame(out)


def daily(m):
    cal = pd.bdate_range("1975-01-01", pd.Timestamp.today())
    f = FD.flow_daily(m, cal)
    return f.shift(1)                         # 장 마감 뒤 값 -> 다음 날부터 사용


def stock_feats(t, m):
    import bt3_data as B3
    prices = B3.kr_full() if m == "KR" else B3.us_full()
    fo = FD.kr_foreign() if m == "KR" else {}
    ud, dvr, f60 = [], [], []
    for sym, d0 in zip(t["sym"], t["sig_date"]):
        p = prices.get(sym)
        if p is None:
            ud.append(np.nan), dvr.append(np.nan), f60.append(np.nan)
            continue
        x = p.loc[:d0]
        c, v = x["Close"].astype(float), x["Volume"].astype(float)
        ch = c.diff().iloc[-50:]
        vv = v.iloc[-50:]
        dn = vv[ch < 0].sum()
        ud.append(vv[ch > 0].sum() / dn if dn > 0 else np.nan)
        dv = (c * v)
        a200 = dv.iloc[-200:].mean()
        dvr.append(dv.iloc[-20:].mean() / a200 if len(dv) >= 200 and a200 > 0 else np.nan)
        s = fo.get(sym)
        if s is not None:
            s = s.loc[:d0].dropna()
            f60.append(float(s.iloc[-1] - s.iloc[-61]) if len(s) > 61 and s.index[-1] >= d0 - pd.Timedelta(days=7) else np.nan)
        else:
            f60.append(np.nan)
    t = t.copy()
    t["ud50"], t["dvr"], t["f60"] = ud, dvr, f60
    return t


def feat_table(t, m, label):
    rows = []
    tests = [("U/D ≥ 1.5 vs < 1.0", "ud50", lambda x: x >= 1.5, lambda x: x < 1.0),
             ("U/D ≥ 1 vs < 1", "ud50", lambda x: x >= 1.0, lambda x: x < 1.0),
             ("거래대금 20/200 ≥ 1.5 vs < 1", "dvr", lambda x: x >= 1.5, lambda x: x < 1.0)]
    if m == "KR":
        tests += [("외국인 60일 증가 vs 감소", "f60", lambda x: x > 0, lambda x: x < 0),
                  ("외국인 +1%p 이상 vs −1%p 이하", "f60", lambda x: x >= 1, lambda x: x <= -1)]
    for nm, c, good, bad in tests:
        r = {"종목 수급 (좋음 vs 나쁨)": nm}
        diffs = []
        for pn, lo, hi in S.TP[m]:
            x = t[(t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31")]
            g, b = x.loc[good(x[c]), "R_E5"], x.loc[bad(x[c]), "R_E5"]
            r[pn] = f"{g.mean():+.2f}/{b.mean():+.2f} ({len(g)}/{len(b)})" if len(g) >= 5 and len(b) >= 5 else "-"
            if len(g) >= 15 and len(b) >= 15:
                diffs.append(g.mean() - b.mean())
        g, b = t.loc[good(t[c]), "R_E5"], t.loc[bad(t[c]), "R_E5"]
        r["차이"], r["t"] = round(g.mean() - b.mean(), 2), round(S.welch_t(g, b), 1)
        r["일관"] = "●" if len(diffs) >= 2 and all(d > 0 for d in diffs) else ("○(반대)" if len(diffs) >= 2 and all(d < 0 for d in diffs) else "")
        rows.append(r)
    print(f"\n### {label}: 종목 수급별 평균R (좋음 / 나쁨 (건수))")
    print(pd.DataFrame(rows).to_string(index=False))


def main(markets):
    S.STATES = FLOW_STATES                      # macro_study 표 함수 재사용
    MT.CANDS = list(FLOW_STATES)
    for m in markets:
        f = daily(m)
        st = flow_states(f)
        S.STATES = {k: FLOW_STATES[k] for k in st.columns}
        MT.CANDS = list(st.columns)
        t = R.load(m)
        b = t[t["base"]] if m == "US" else t[t["base"] & ~t["spac"]]
        rule = b[(b["rr_unc"] >= 3) & (b["regime"] == 1) & (b["cz"] >= 1.77)] if m == "US" else b[b["last_contr"] <= 8]
        S.trade_table(rule, st, m, f"{m} 현재 규칙 거래 ({len(rule)})")
        MT.monthly_test(rule, st, m, f"{m} 현재 규칙 거래")
        S.trade_table(b, st, m, f"{m} 기본 셋업 전체 ({len(b)})")
        MT.monthly_test(b, st, m, f"{m} 기본 셋업 전체")
        S.index_table(bt3._index_close(m), st, m)
        rf = stock_feats(rule, m)
        feat_table(rf, m, f"{m} 현재 규칙 거래")
        bf = stock_feats(b, m)
        feat_table(bf, m, f"{m} 기본 셋업 전체")
        bf.to_pickle(FD.BT / f"flow_feats_{m}.pkl")
        print("\n현재 상태:", {k: (None if pd.isna(v) else int(v)) for k, v in st.dropna(how="all").iloc[-1].items()})
        print({c: round(float(f[c].dropna().iloc[-1]), 3) for c in f.columns if f[c].notna().any()})


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if a in ("US", "KR")] or ["US", "KR"])
