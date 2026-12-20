"""실러 내러티브 ↔ 지수·주도주. python research/narrative_study.py

내러티브 강도(narrative_data.intensity): 묶음 관심도의 log(최근 4주 / 직전 1년 중앙값). 0 = 평소, 0.69 = 2배.
국면 (결과 보기 전 고정): '전염' = 강도 > log 2 (평소의 2배 이상), '잠잠' = 그 밖.
방향은 정하지 않는다 (실러: 공포 이야기는 공포 매도로 이어질 수도, 바닥 신호일 수도). 대신
  전반(2015-07~2020) · 후반(2021~) 두 구간 모두 같은 방향이고, 미국·한국 지수 모두에서 같은 방향이어야 후보.
신호 시점: 주간 값(금요일까지 합) -> 다음 거래일부터 사용.
"""
import numpy as np
import pandas as pd

import bt3
import bt3_rules as R
import macro_study as S
import narrative_data as N

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
HALVES = [("2015~20", "2015", "2020"), ("2021~26", "2021", "2026")]
TH = np.log(2)


def weekly_intensity():
    w = N.wiki()
    out = {}
    for (lang, g), df in w.items():
        if df.shape[1]:
            out[f"{g}" if lang == "en" else f"{g}(한)"] = N.intensity(df)
    try:
        for g, s in N.naver().items():
            out[f"{g}(네이버)"] = N.intensity(s.to_frame(), freq=None)
    except Exception as e:                      # 키 문제면 네이버 없이
        print("네이버 제외:", str(e)[:80])
    return pd.DataFrame(out)


def to_daily(wk, cal):
    x = wk.copy()
    x.index = x.index + pd.Timedelta(days=1)              # 금요일 집계 -> 토요일부터 앎
    return x.reindex(cal.union(x.index)).ffill().reindex(cal).shift(1)


def index_test(wk):
    rows = []
    for m in ("US", "KR"):
        c = bt3._index_close(m).astype(float)
        c = c.loc["2015-06":]
        d = to_daily(wk, c.index)
        for h, lab in ((21, "1개월"), (63, "3개월")):
            fwd = np.log(c.shift(-h) / c)
            # 겹치지 않게: 1개월은 월말, 3개월은 분기말 표본
            idx = c.groupby(c.index.to_period("M" if h == 21 else "Q")).tail(1).index
            for g in wk.columns:
                x = pd.DataFrame({"f": fwd, "s": d[g]}).loc[idx].dropna()
                if len(x) < 20:
                    continue
                on = x["s"] > TH
                r = {"시장": m, "기간": lab, "내러티브": g, "전염 비중%": round(on.mean() * 100)}
                diffs = []
                for pn, lo, hi in HALVES:
                    y = x.loc[lo:f"{hi}-12-31"]
                    o = y["s"] > TH
                    a, b = y.loc[o, "f"], y.loc[~o, "f"]
                    r[pn] = f"{a.mean() * 1200 / (h / 21):+.0f}/{b.mean() * 1200 / (h / 21):+.0f} ({len(a)})" if len(a) >= 3 else f"- ({len(a)})"
                    diffs.append(a.mean() - b.mean() if len(a) >= 3 else np.nan)
                a, b = x.loc[on, "f"], x.loc[~on, "f"]
                r["t"] = round(S.welch_t(a, b), 1) if len(a) >= 5 else np.nan
                r["방향"] = ("+" if all(z > 0 for z in diffs) else "−" if all(z < 0 for z in diffs) else "") if not any(np.isnan(diffs)) else ""
                rows.append(r)
    t = pd.DataFrame(rows)
    print("\n### 지수 다음 수익 (연율 %)  칸 = 전염 중 / 잠잠 (전염 표본 수).  방향 = 두 구간 같은 부호")
    for (m, lab), y in t.groupby(["시장", "기간"], sort=False):
        print(f"\n[{m} {lab}]")
        print(y.drop(columns=["시장", "기간"]).to_string(index=False))
    return t


def corr_with_level(wk):
    """강도 수준(연속값)과 다음 3개월 수익의 순위상관, 구간별."""
    rows = []
    for m in ("US", "KR"):
        c = bt3._index_close(m).astype(float).loc["2015-06":]
        d = to_daily(wk, c.index)
        fwd = np.log(c.shift(-63) / c)
        idx = c.groupby(c.index.to_period("Q")).tail(1).index
        for g in wk.columns:
            x = pd.DataFrame({"f": fwd, "s": d[g]}).loc[idx].dropna()
            r = {"시장": m, "내러티브": g}
            for pn, lo, hi in HALVES:
                y = x.loc[lo:f"{hi}-12-31"]
                r[pn] = round(y["s"].rank().corr(y["f"].rank()), 2) if len(y) >= 8 else np.nan   # 순위상관 (scipy 없이)
            rows.append(r)
    print("\n### 강도 ↔ 다음 3개월 지수 수익 순위상관 (분기말 표본, 구간별)")
    print(pd.DataFrame(rows).to_string(index=False))


def trade_test(wk):
    rows = []
    for m in ("US", "KR"):
        t = R.load(m)
        b = t[t["base"]] if m == "US" else t[t["base"] & ~t["spac"]]
        rule = b[(b["rr_unc"] >= 3) & (b["regime"] == 1) & (b["cz"] >= 1.77)] if m == "US" else b[b["last_contr"] <= 8]
        for lab, tt in (("규칙", rule), ("기본 셋업", b)):
            tt = tt[tt["sig_date"] >= "2015-07-01"]
            cal = pd.bdate_range("2015-06-01", pd.Timestamp.today())
            d = to_daily(wk, cal)
            S_ = d.reindex(tt["sig_date"]).set_axis(tt.index)
            for g in wk.columns:
                on = S_[g] > TH
                ok = S_[g].notna()
                mo = tt["sig_date"].dt.to_period("M")
                gm = pd.DataFrame({"mo": mo, "R": tt["R_E5"], "on": on}).loc[ok].groupby("mo").agg(R=("R", "mean"), on=("on", "max"))
                r = {"시장": m, "거래": f"{lab} {len(tt)}", "내러티브": g}
                diffs = []
                for pn, lo, hi in HALVES:
                    y = gm.loc[pd.Period(f"{lo}-01", "M"):pd.Period(f"{hi}-12", "M")]
                    a, bb = y.loc[y["on"], "R"], y.loc[~y["on"], "R"]
                    r[pn] = f"{a.mean():+.2f}/{bb.mean():+.2f} ({len(a)}개월)" if len(a) >= 3 else f"- ({len(a)})"
                    diffs.append(a.mean() - bb.mean() if len(a) >= 3 else np.nan)
                a, bb = gm.loc[gm["on"], "R"], gm.loc[~gm["on"], "R"]
                r["월단위 t"] = round(S.welch_t(a, bb), 1) if len(a) >= 5 else np.nan
                r["방향"] = ("+" if all(z > 0 for z in diffs) else "−" if all(z < 0 for z in diffs) else "") if not any(np.isnan(diffs)) else ""
                rows.append(r)
    t = pd.DataFrame(rows)
    print("\n### 주도주 거래 월 평균R  칸 = 전염 중 / 잠잠 (전염 개월 수)")
    for (m, lab), y in t.groupby(["시장", "거래"], sort=False):
        print(f"\n[{m} {lab}]")
        print(y.drop(columns=["시장", "거래"]).to_string(index=False))


def current(wk):
    last = wk.dropna(how="all").iloc[-1]
    print(f"\n### 현재 내러티브 강도 ({wk.dropna(how='all').index[-1].date()} 주)  평소의 몇 배")
    for g, v in last.sort_values(ascending=False).items():
        if pd.notna(v):
            print(f"  {g:22s} {np.exp(v):.2f}배{'  ← 전염 중' if v > TH else ''}")
    # 최근 1년 정점
    print("\n최근 2년 전염 구간 (강도 > 2배, 시작 주)")
    for g in wk.columns:
        s = wk[g].loc[pd.Timestamp.today() - pd.Timedelta(days=730):] > TH
        st = s.astype(int).diff().fillna(0)
        starts = list(st[st == 1].index.strftime("%Y-%m"))
        if starts:
            print(f"  {g}: {', '.join(starts)}")


if __name__ == "__main__":
    wk = weekly_intensity()
    wk.to_pickle(N.BT / "narr_intensity.pkl")
    print("내러티브:", list(wk.columns))
    print("전염 비중% (2015-07~):", (wk.loc["2015-07":] > TH).mean().mul(100).round().to_dict())
    index_test(wk)
    corr_with_level(wk)
    trade_test(wk)
    current(wk)
