"""테마 과열(거래대금 쏠림) 견고성 + 계좌 효과. python research/narrative_test.py [KR|US]

쏠림 s = 테마 업종의 20일 거래대금 비중 ÷ 직전 N년 중앙값. 과열 = s > 문턱.
1) 문턱(1.5·2·3배) × 기준 기간(1·3년)을 바꿔도 '과열 테마 매수가 나쁘다'가 유지되는지 (월 단위 t, 구간별)
2) 주도주 계좌: 과열 테마 매수 건너뛰기 / 리스크 절반 -> 구간별 연수익·MDD·샤프
"""
import sys

import numpy as np
import pandas as pd

import bt3
import macro_study as S
import narrative_theme as NT

pd.set_option("display.width", 260)


def share_ratio(P, m, base_days):
    out = {}
    for th in NT.THEMES[m]:
        if f"{th}|share" not in P:
            continue
        x = P[f"{th}|share"].where(P[f"{th}|n"] >= 5)
        base = x.shift(20).rolling(base_days, min_periods=int(base_days * 0.66)).median()
        out[th] = (x / base).shift(1)
    return pd.DataFrame(out)


def trade_ratio(t, sr):
    v = pd.Series(np.nan, index=t.index)
    for th in sr.columns:
        sel = t["theme"] == th
        if sel.any():
            v[sel] = sr[th].reindex(t.loc[sel, "sig_date"]).values
    return v


def grid(t, P, m, label):
    rows = []
    for bd, bn in ((250, "1년"), (750, "3년")):
        v = trade_ratio(t, share_ratio(P, m, bd))
        for th in (1.5, 2.0, 3.0):
            hot = v > th
            ok = v.notna()
            d = t.assign(mo=t["sig_date"].dt.to_period("M"))
            a = d[hot].groupby("mo")["R_E5"].mean()
            b = d[ok & ~hot].groupby("mo")["R_E5"].mean()
            r = {"기준": bn, "과열 문턱": f"{th}배", "과열 비중%": round(hot.sum() / max(ok.sum(), 1) * 100)}
            dif = []
            for pn, lo, hi in NT.PER[m]:
                sel = (t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31")
                x, y = t.loc[sel & hot, "R_E5"], t.loc[sel & ok & ~hot, "R_E5"]
                r[pn] = f"{x.mean():+.2f}/{y.mean():+.2f} ({len(x)})" if len(x) >= 5 else f"- ({len(x)})"
                dif.append(x.mean() - y.mean() if len(x) >= 10 else np.nan)
            r["월단위 t"] = round(S.welch_t(a, b), 1)
            dd = [z for z in dif if not np.isnan(z)]
            r["일관"] = "●" if len(dd) >= 2 and all(z < 0 for z in dd) else ""
            rows.append(r)
    print(f"\n### {label}: 과열 테마 매수 / 나머지 테마 매수 평균R (과열 건수)")
    print(pd.DataFrame(rows).to_string(index=False))


def account(t, P, m, label):
    import bt3_data as B3
    prices = B3.kr_full() if m == "KR" else B3.us_full()
    ic = bt3._index_close(m)
    v = trade_ratio(t, share_ratio(P, m, 750))
    variants = {"현재 규칙": t}
    for th in (2.0, 3.0):
        variants[f"과열({th:.0f}배) 테마 건너뛰기"] = t[~(v > th)]
    st, _ = NT.stages(m)
    if not st["관심"].empty:
        a = trade_ratio(t, st["관심"])                 # 0 잠잠 1 확산 2 과열
        src = "공시 언급" if m == "US" else "네이버 검색"
        variants[f"{src} 과열 테마 건너뛰기"] = t[~(a == 2)]
        variants[f"{src} 확산·과열 테마 건너뛰기"] = t[~(a >= 1)]
        variants[f"{src} 확산 테마만 + 테마 밖"] = t[(a == 1) | t["theme"].isna() | a.isna()]
    rows = []
    for nm, x in variants.items():
        eq = bt3.portfolio(m, x, prices, ic)
        r = {"규칙": nm, "거래": len(x)}
        for pn, lo, hi in NT.PER[m]:
            e = eq.loc[lo:f"{hi}-12-31"]
            if len(e) > 50:
                mm = bt3.metrics(e)
                r[pn] = f"{mm['연수익%']:.1f}% ({mm['MDD%']:.0f}%) {mm['샤프']:.2f}"
        rows.append(r)
    print(f"\n### {label}: 주도주 계좌 (1% 리스크)  칸 = 연수익 (MDD) 샤프")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    for m in [a for a in sys.argv[1:] if a in ("KR", "US")] or ["KR", "US"]:
        P = NT.theme_panel(m)
        rule, b = NT.trades(m)
        rule, b = rule[rule["theme"].notna()], b[b["theme"].notna()]
        if "acct" not in sys.argv:
            grid(rule, P, m, f"{m} 현재 규칙 (테마 연결 {len(rule)})")
            grid(b, P, m, f"{m} 기본 셋업 (테마 연결 {len(b)})")
        r_all, _ = NT.trades(m)
        account(r_all, P, m, m)


if __name__ == "__main__":
    main()
