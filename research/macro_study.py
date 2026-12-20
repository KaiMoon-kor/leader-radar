"""거시 국면 ↔ 주도주 레이더 성과 연구. python macro_study.py

질문 1 (주도주): 신호일의 거시 국면이 나쁠 때 레이더 거래의 평균 R 이 낮은가?
질문 2 (지수): 거시 국면이 나쁠 때 지수의 다음 1개월 수익이 낮은가? 200일선 규칙에 더해 정보가 있는가?

과최적화 방지
- 국면 정의는 결과를 보기 전에 문헌·관행대로 고정한다 (아래 STATES, 문턱은 둥근 숫자).
- '나쁜 국면'의 방향도 미리 정한다. 세 구간 모두 같은 방향(나쁨 < 좋음)이어야 후보.
- 지표 12개 × 시장 2개를 동시에 보므로 한 구간·한 시장만 좋은 결과는 우연으로 본다.
"""
import numpy as np
import pandas as pd

import bt3
import bt3_rules as R
import macro_data as M

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

# 이름: (나쁜 국면 조건, 설명)
STATES = {
    "커브 역전": (lambda f: f["curve"] < 0, "10년물 < 3개월물"),
    "급격한 금리인상": (lambda f: f["irx_chg6"] > 1.0, "3개월물 6개월간 +1%p 초과"),
    "장기금리 급등": (lambda f: f["tnx_chg6"] > 1.0, "10년물 6개월간 +1%p 초과"),
    "금융여건 긴축": (lambda f: f["nfci"] > 0, "NFCI > 0 (평균보다 빡빡)"),
    "금융여건 악화": (lambda f: f["nfci_chg13"] > 0.25, "NFCI 3개월 +0.25 초과"),
    "신용 긴축": (lambda f: f["nfci_credit"] > 0.5, "NFCI 신용 하위지수 > 0.5"),
    "경기침체(Sahm)": (lambda f: f["sahm"] >= 0.5, "실업률 3개월평균 − 12개월 최저 ≥ 0.5%p"),
    "실업률 상승": (lambda f: f["unrate_chg12"] > 0.5, "실업률 1년간 +0.5%p 초과"),
    "고물가 상승": (lambda f: (f["cpi_yoy"] > 0.04) & (f["cpi_yoy_chg6"] > 0), "CPI 4% 초과 & 6개월 전보다 높음"),
    "미국 경기 수축": (lambda f: (f["cli_us"] < 100) & (f["cli_us_chg6"] < 0), "OECD 선행지수 100 아래 & 하락"),
    "미국 경기 둔화(100위 하락)": (lambda f: (f["cli_us"] >= 100) & (f["cli_us_chg6"] < 0), "선행지수 100 위 & 하락"),
    "미국 경기 회복": (lambda f: (f["cli_us"] < 100) & (f["cli_us_chg6"] >= 0), "선행지수 100 아래 & 상승"),
    "달러 강세": (lambda f: f["dxy_mom6"] > 0.05, "달러지수 6개월 +5% 초과"),
    "유가 급등": (lambda f: f["oil_yoy"] > 0.5, "WTI 1년 +50% 초과 (2000~)"),
    "구리/금 하락": (lambda f: f["cu_au_mom6"] < -0.1, "구리/금 6개월 −10% 미만 (2000~)"),
    "한국 경기 수축": (lambda f: (f["cli_kr"] < 100) & (f["cli_kr_chg6"] < 0), "한국 선행지수 100 아래 & 하락"),
    "한국 경기 회복": (lambda f: (f["cli_kr"] < 100) & (f["cli_kr_chg6"] >= 0), "한국 선행지수 100 아래 & 상승"),
    "원화 약세": (lambda f: f["krw_mom6"] > 0.05, "원/달러 6개월 +5% 초과 (2004~)"),
}
TP = {"US": [("1975~94", "1975", "1994"), ("1995~09", "1995", "2009"), ("2010~26", "2010", "2026")],
      "KR": [("1991~04*", "1991", "2004"), ("2005~14", "2005", "2014"), ("2015~26", "2015", "2026")]}


def states(f):
    out = {}
    for k, (fn, _) in STATES.items():
        s = fn(f).astype(float)
        out[k] = s.where(fn(f).notna() & f.notna().any(axis=1))
    # 각 조건의 원천 지표가 NaN 이면 NaN
    df = pd.DataFrame(out)
    src = {"커브 역전": "curve", "급격한 금리인상": "irx_chg6", "장기금리 급등": "tnx_chg6", "금융여건 긴축": "nfci",
           "금융여건 악화": "nfci_chg13", "신용 긴축": "nfci_credit", "경기침체(Sahm)": "sahm", "실업률 상승": "unrate_chg12",
           "고물가 상승": "cpi_yoy_chg6", "미국 경기 수축": "cli_us_chg6", "미국 경기 둔화(100위 하락)": "cli_us_chg6",
           "미국 경기 회복": "cli_us_chg6", "달러 강세": "dxy_mom6", "유가 급등": "oil_yoy", "구리/금 하락": "cu_au_mom6",
           "한국 경기 수축": "cli_kr_chg6", "한국 경기 회복": "cli_kr_chg6", "원화 약세": "krw_mom6"}
    for k, c in src.items():
        df.loc[f[c].isna(), k] = np.nan
    return df


def welch_t(a, b):
    if len(a) < 5 or len(b) < 5:
        return np.nan
    return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b))


def trade_table(t, st, m, label):
    S = st.reindex(t["sig_date"]).set_axis(t.index)
    rows = []
    for k in STATES:
        bad = S[k]
        if bad.notna().sum() < 50:
            continue
        r = {"국면(나쁨)": k}
        diffs = []
        for pn, lo, hi in TP[m]:
            sel = (t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31") & bad.notna()
            b, g = t.loc[sel & (bad == 1), "R_E5"], t.loc[sel & (bad == 0), "R_E5"]
            r[pn] = f"{b.mean():+.2f}/{g.mean():+.2f} ({len(b)})" if len(b) >= 5 else f"- ({len(b)})"
            diffs.append(b.mean() - g.mean() if len(b) >= 15 else np.nan)
        b, g = t.loc[bad == 1, "R_E5"], t.loc[bad == 0, "R_E5"]
        r["전체 차이"] = round(b.mean() - g.mean(), 2)
        r["t"] = round(welch_t(b, g), 1)
        r["나쁨 비중%"] = round(len(b) / (len(b) + len(g)) * 100)
        d = [x for x in diffs if not np.isnan(x)]
        r["일관"] = "●" if len(d) >= 2 and all(x < 0 for x in d) else ("○(반대)" if len(d) >= 2 and all(x > 0 for x in d) else "")
        rows.append(r)
    print(f"\n### {label}  (칸 = 나쁜 국면 평균R / 나머지 평균R (나쁜 국면 건수))")
    print(pd.DataFrame(rows).to_string(index=False))


def index_table(ic, st, m):
    """월말마다: 다음 21거래일 지수 수익 (로그, 연율 %). 200일선 위/아래 각각에서 국면별 비교."""
    c = ic.astype(float)
    fwd = np.log(c.shift(-21) / c)
    above = c > c.rolling(200).mean()
    me = c.groupby(c.index.to_period("M")).tail(1).index
    d = pd.DataFrame({"fwd": fwd, "above": above}).loc[me].join(st, how="left").dropna(subset=["fwd"])
    rows = []
    for k in STATES:
        if d[k].notna().sum() < 60:
            continue
        r = {"국면(나쁨)": k}
        diffs = []
        for pn, lo, hi in TP[m]:
            x = d.loc[lo:f"{hi}-12-31"]
            x = x[x[k].notna()]
            b, g = x.loc[x[k] == 1, "fwd"], x.loc[x[k] == 0, "fwd"]
            r[pn] = f"{b.mean() * 1200:+.0f}/{g.mean() * 1200:+.0f} ({len(b)})" if len(b) >= 6 else f"- ({len(b)})"
            diffs.append(b.mean() - g.mean() if len(b) >= 12 else np.nan)
        x = d[d[k].notna()]
        for nm, msk in [("200위", x["above"]), ("200아래", ~x["above"])]:
            y = x[msk]
            b, g = y.loc[y[k] == 1, "fwd"], y.loc[y[k] == 0, "fwd"]
            r[nm] = f"{b.mean() * 1200:+.0f}/{g.mean() * 1200:+.0f} ({len(b)})" if len(b) >= 6 else f"- ({len(b)})"
        b, g = x.loc[x[k] == 1, "fwd"], x.loc[x[k] == 0, "fwd"]
        r["t"] = round(welch_t(b, g), 1)
        dd = [z for z in diffs if not np.isnan(z)]
        r["일관"] = "●" if len(dd) >= 2 and all(z < 0 for z in dd) else ("○(반대)" if len(dd) >= 2 and all(z > 0 for z in dd) else "")
        rows.append(r)
    nm = "S&P500" if m == "US" else "코스피"
    print(f"\n### {nm} 다음 1개월 수익 (연율 %, 월말 표본)  칸 = 나쁜 국면 / 나머지 (나쁜 국면 개월 수)")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    f = M.macro_daily()
    st = states(f)
    for m in ("US", "KR"):
        t = R.load(m)
        b = t[t["base"]] if m == "US" else t[t["base"] & ~t["spac"]]
        if m == "US":
            rule = b[(b["rr_unc"] >= 3) & (b["regime"] == 1) & (b["cz"] >= 1.77)]
            trade_table(rule, st, m, "미국 v5 거래 (1,428건)")
            trade_table(b, st, m, "미국 기본 셋업 전체 (필터 전, 표본 큼)")
        else:
            rule = b[b["last_contr"] <= 8]
            trade_table(rule, st, m, "한국 v6 거래")
            trade_table(b, st, m, "한국 기본 셋업 전체")
        index_table(bt3._index_close(m), st, m)


if __name__ == "__main__":
    main()
