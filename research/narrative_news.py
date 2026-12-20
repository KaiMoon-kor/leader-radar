"""대중 언론(가디언) 기사량으로 테마 이야기의 '대중화·과열' 측정 + 공시 확산과 조합. python research/narrative_news.py [fetch] [acct]

가설 (사용자 정의 + 앞선 결과): 이야기는 기업(공시) -> 대중(언론) 순으로 퍼진다.
  '아는 사람만 아는 확산' = 공시 언급 확산(1.25배 초과) & 언론은 아직 평소 수준(1.25배 이하)  -> 가장 좋은 매수
  '대중화' = 언론 기사량이 평소의 1.25배 초과, '과열' = 2배 초과                                   -> 나빠짐
측정: 가디언 오픈 플랫폼 (1999~ 월별). 테마 구절은 공시 검색과 같은 것 (narrative_theme.THEMES, 미리 고정).
  기사 비중 = 구절 기사 수 ÷ 그달 전체 기사 수. 강도 = log(최근 2개월 평균 / 직전 12개월 중앙값). 달이 끝난 다음 날부터 사용.
뉴욕타임스는 키 발급 오류로 제외.
"""
import sys
import time

import numpy as np
import pandas as pd
import requests

import bt3
import macro_study as S
import narrative_theme as NT
import narrative_test as NX

pd.set_option("display.width", 260)


def _g(params):
    import config as C
    p = {"api-key": C.GUARDIAN_API_KEY, "page-size": 1, **params}
    for k in range(5):
        try:
            r = requests.get("https://content.guardianapis.com/search", params=p, timeout=30)
            if r.status_code == 200:
                return r.json()["response"]["total"]
            if r.status_code == 429:
                time.sleep(5 + 5 * k)
                continue
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return np.nan


class DailyLimit(Exception):
    pass


def guardian(refresh=False):
    """{테마: 분기별 기사 수, '_전체': 분기별 전체 기사 수} 2001Q1~.
    무료 키는 하루 500회 -> 테마(시리즈)마다 따로 저장, 하루 한도에 닿으면 멈추고 다음 날 이어 받기."""
    import hashlib
    qs = pd.period_range("2001Q1", pd.Timestamp.today().to_period("Q"), freq="Q")
    out = {}
    for th, v in [("_전체", None)] + list(NT.THEMES["US"].items()):
        f = NT.BT / f"narr_guardian_{hashlib.md5(th.encode()).hexdigest()[:8]}.pkl"
        if f.exists() and not refresh:
            out[th] = pd.read_pickle(f)
            continue
        q = " OR ".join(f'"{p}"' for p in v["edgar"]) if v else None
        vals = []
        for qq in qs:
            par = {"from-date": f"{qq.start_time:%Y-%m-%d}", "to-date": f"{qq.end_time:%Y-%m-%d}"}
            if q:
                par["q"] = q
            x = _g(par)
            if np.isnan(x):
                raise DailyLimit(f"{th} 도중 한도/오류 — 내일 다시 실행")
            vals.append(x)
            time.sleep(1.05)                              # 분당 60회 한도
        s = pd.Series(vals, index=qs, dtype=float)
        s.to_pickle(f)
        out[th] = s
        print("  가디언", th, int(s.sum()), flush=True)
    return out


def news_stage(cal):
    g = guardian()
    tot = g["_전체"].replace(0, np.nan)
    out = {}
    for th, s in g.items():
        if th.startswith("_"):
            continue
        r = (s + 0.5) / tot
        a = np.log(r / r.shift(1).rolling(4, min_periods=3).median())      # 이번 분기 vs 직전 4분기 중앙값
        a.index = a.index.end_time.normalize() + pd.Timedelta(days=1)
        out[th] = NT.stage_from(a).reindex(cal.union(a.index)).ffill(limit=100).reindex(cal).shift(1)
    return pd.DataFrame(out)


def combo_table(t, ed, nw, label):
    e = NX.trade_ratio(t, ed)          # 공시 단계 0/1/2
    n = NX.trade_ratio(t, nw)          # 언론 단계
    ok = e.notna() & n.notna()
    groups = {
        "테마 밖": t["theme"].isna(),
        "공시 확산·언론 잠잠 (아는 사람만)": ok & (e >= 1) & (n == 0),
        "공시 확산·언론 대중화(1.25~2배)": ok & (e >= 1) & (n == 1),
        "언론 과열(2배+)": ok & (n == 2),
        "공시 잠잠·언론 대중화": ok & (e == 0) & (n == 1),
        "공시·언론 모두 잠잠": ok & (e == 0) & (n == 0),
    }
    per = [("1999~09", "1999", "2009"), ("2010~17", "2010", "2017"), ("2018~26", "2018", "2026")]
    rows = []
    for nm, msk in groups.items():
        r = {"구분": nm}
        for pn, lo, hi in per:
            x = t.loc[msk & (t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31"), "R_E5"]
            r[pn] = f"{x.mean():+.2f} ({len(x)})" if len(x) >= 5 else f"- ({len(x)})"
        x = t.loc[msk, "R_E5"]
        r["전체"] = f"{x.mean():+.2f} ({len(x)})"
        rows.append(r)
    a, b = NT.month_cmp(t, groups["공시 확산·언론 잠잠 (아는 사람만)"], ok & ~groups["공시 확산·언론 잠잠 (아는 사람만)"])
    a2, b2 = NT.month_cmp(t, groups["언론 과열(2배+)"], ok & ~groups["언론 과열(2배+)"])
    print(f"\n### {label}  평균R (건수)   월단위 t: '아는 사람만' vs 나머지 테마 {S.welch_t(a, b):+.1f}, 언론 과열 vs 나머지 {S.welch_t(a2, b2):+.1f}")
    print(pd.DataFrame(rows).to_string(index=False))
    # 언론 단계만
    rows = []
    for k, nm in ((0, "언론 잠잠"), (1, "언론 대중화"), (2, "언론 과열")):
        r = {"언론 단계": nm}
        for pn, lo, hi in per:
            x = t.loc[(n == k) & (t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31"), "R_E5"]
            r[pn] = f"{x.mean():+.2f} ({len(x)})" if len(x) >= 5 else f"- ({len(x)})"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False))
    return e, n


def account(t, e, n):
    import bt3_data as B3
    prices, ic = B3.us_full(), bt3._index_close("US")
    know = (e >= 1) & (n == 0)
    v = {"현재 규칙": t, "언론 과열 테마 건너뛰기": t[~(n == 2)], "언론 대중화·과열 테마 건너뛰기": t[~(n >= 1)],
         "테마 거래는 '아는 사람만'일 때만": t[t["theme"].isna() | e.isna() | n.isna() | know]}
    rows = []
    for nm, x in v.items():
        eq = bt3.portfolio("US", x, prices, ic)
        r = {"규칙": nm, "거래": len(x)}
        for pn, lo, hi in (("1999~09", "1999", "2009"), ("2010~17", "2010", "2017"), ("2018~26", "2018", "2026")):
            mm = bt3.metrics(eq.loc[lo:f"{hi}-12-31"])
            r[pn] = f"{mm['연수익%']:.1f}% ({mm['MDD%']:.0f}%) {mm['샤프']:.2f}"
        rows.append(r)
    print("\n### 미국 주도주 계좌 (1% 리스크)  칸 = 연수익 (MDD) 샤프")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    if "fetch" in sys.argv:
        try:
            guardian()
        except DailyLimit as e:
            print(e)
        return
    st, P = NT.stages("US")
    nw = news_stage(P.index)
    rule, b = NT.trades("US")
    e, n = combo_table(rule, st["관심"], nw, "미국 현재 규칙")
    combo_table(b, st["관심"], nw, "미국 기본 셋업")
    if "acct" in sys.argv:
        account(rule, e, n)
    print("\n현재 언론 단계 (0 잠잠 1 대중화 2 과열):", nw.dropna(how="all").iloc[-1].to_dict())


if __name__ == "__main__":
    main()
