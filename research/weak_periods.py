"""최근 약한 구간 원인 연구. python research/weak_periods.py [KR|US]

약한 구간: 미국 2025~ (+0.13R), 한국 2015~24 (+0.18R). 비교: 나머지 구간.
1) 분해: 연도별, 승률·평균 이익·평균 손실·5일 안 손절(실패 돌파) 비율, 필터 전 셋업과 비교 (환경 탓인지 규칙 탓인지)
2) 특징별 (결과 보기 전 고정한 나눔): 약한 구간에서 나쁜 거래를 가르는 특징이 다른 구간에서도 같은 방향인가
"""
import sys

import numpy as np
import pandas as pd

import bt3
import macro_study as S

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 200)

PER = {"US": [("1985~04", "1985", "2004"), ("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2026")],
       "KR": [("1991~04", "1991", "2004"), ("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2026")]}
WEAK = {"US": "2025~", "KR": "2015~24"}


def comp(t):
    r = t["R_E5"]
    if len(r) < 5:
        return {"건수": len(r)}
    return {"건수": len(r), "평균R": round(r.mean(), 2), "승률%": round((r > 0).mean() * 100), "평균 이익R": round(r[r > 0].mean(), 2),
            "평균 손실R": round(r[r <= 0].mean(), 2), "5일내 손절%": round(((r <= -0.9) & (t["days_E5"] <= 5)).mean() * 100),
            "3R+%": round((r >= 3).mean() * 100, 1), "보유일": int(t["days_E5"].median())}


def per(t, m, lo, hi):
    return t[(t["entry_date"] >= lo) & (t["entry_date"] <= f"{hi}-12-31")]


def splits(t, m):
    s = {
        "거래량 조용(5일 < 50일 평균)": t["vr5"] < 1,
        "RS 90+": t["rs"] >= 90,
        "VCP(A등급)": t["grade"] == "A",
        "베이스 짧음(<40일)": t["base_len"] < 40,
        "베이스 깊음(>30%)": t["depth"] > 0.30,
        "변동성 큼(ATR% 상위 1/3)": t["atrp"] > t["atrp"].quantile(2 / 3),
        "돌파 거래량 1.5배+": t["bo_vol"] >= 1.5,
        "52주 고가 근접(98%+)": t["hi52p"] >= 0.98,
        "한 달 급등(ret21 > 20%)": t["ret21"] > 0.20,
        "손절폭 작음(<5%)": t["stop_pct"] < 0.05,
        "손익비 5+": t["rr_unc"] >= 5,
    }
    if "sp_up50" in t:
        s["S&P 50일선 위"] = t["sp_up50"] == 1
    if "ks_up50" in t:
        s["코스피 50일선 위"] = t["ks_up50"] == 1
    if "kq_up" in t:
        s["코스닥 200일선 위"] = t["kq_up"] == 1
    if "mkt2" in t:
        s["mkt2"] = t["mkt2"] == 1
    return {k: v.fillna(False).astype(bool) for k, v in s.items()}


def run(m):
    allt, t = bt3.v5(m)
    for x in (allt, t):
        x["yr"] = x["entry_date"].dt.year
    print(f"\n{'=' * 16} {m}  현재 규칙 {len(t)}건 / 필터 전 셋업 {len(allt)}건  — 약한 구간 {WEAK[m]}")
    rows = []
    for pn, lo, hi in PER[m]:
        rows.append({"구간": pn, "대상": "규칙", **comp(per(t, m, lo, hi))})
        rows.append({"구간": pn, "대상": "필터 전", **comp(per(allt, m, lo, hi))})
    print("\n### 1) 구간 분해")
    print(pd.DataFrame(rows).to_string(index=False))
    y = t.groupby("yr")["R_E5"].agg(["count", "mean"]).round(2)
    ya = allt.groupby("yr")["R_E5"].mean().round(2)
    y["필터 전"] = ya
    print("\n연도별 (2010~):")
    print(y.loc[2010:].T.to_string())
    print("\n### 2) 특징별: 해당 / 나머지 평균R (해당 건수). 규칙 거래")
    sp = splits(t, m)
    rows = []
    for k, msk in sp.items():
        r = {"특징": k, "비중%": round(msk.mean() * 100)}
        dif = {}
        for pn, lo, hi in PER[m]:
            sel = (t["entry_date"] >= lo) & (t["entry_date"] <= f"{hi}-12-31")
            a, b = t.loc[sel & msk, "R_E5"], t.loc[sel & ~msk, "R_E5"]
            r[pn] = f"{a.mean():+.2f}/{b.mean():+.2f} ({len(a)})" if len(a) >= 8 and len(b) >= 8 else f"- ({len(a)})"
            if len(a) >= 8 and len(b) >= 8:
                dif[pn] = a.mean() - b.mean()
        a, b = (t[msk].assign(mo=t["entry_date"].dt.to_period("M")).groupby("mo")["R_E5"].mean(),
                t[~msk].assign(mo=t["entry_date"].dt.to_period("M")).groupby("mo")["R_E5"].mean())
        r["월 t"] = round(S.welch_t(a, b), 1)
        sg = [np.sign(v) for v in dif.values()]
        r["방향 일관"] = "●" if len(sg) >= 3 and abs(sum(sg)) == len(sg) else ""
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    for m in [a for a in sys.argv[1:] if a in ("KR", "US")] or ["US", "KR"]:
        run(m)
