"""주도 섹터 사례집 + 선행 신호 검증. python research/narrative_cases.py [KR|US]

주도 섹터 = 업종(한국 WICS 산업군, 미국 Industry)의 동일가중 6개월 시장 대비 수익이 전 업종 중 상위 10%.
사례 = 6개월 이상 주도가 아니다가 처음 주도가 된 달.
선행 신호 (월말, 결과 보기 전에 고정. 모두 그달 말까지 알 수 있는 값):
  P1 초기 모멘텀: 3개월 상대수익 상위 30% 이면서 6개월은 아직 상위 10% 아님
  P2 업종 안 폭 급증: 200일선 위 종목 비율 3개월 +25%p 이상
  P3 신고가 확산: 52주 신고가 종목 비율 20% 이상 (월말 기준 최근 20일 안)
  P4 거래대금 확산: 시장 거래대금 중 업종 비중이 직전 3년 중앙값의 1.25~2배
  P5 조합: P1 & (P2 또는 P3) & 거래대금 과열(2배 초과) 아님
질문: 신호가 켜진 업종이 다음 6개월 안에 주도 섹터가 될 확률 (평소 확률 대비 몇 배), 다음 6개월 시장 대비 수익.
업종은 현재 분류를 과거에 적용 (한국 상폐 종목은 업종 없음 -> 제외). 업종 안 유동성 종목 5개 이상만.
"""
import json
import sys

import numpy as np
import pandas as pd

import bt3_data as B3
import narrative_theme as NT

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 200)


def groups(m):
    if m == "KR":
        return json.loads((NT.ROOT / "track" / "kr_sectors.json").read_text(encoding="utf-8"))
    import data as D
    ul = D.us_listing()
    g = dict(zip(ul["Symbol"], ul["Industry"]))
    drop = {"폐쇄형 펀드", "투자 지주 회사", "투자 관리 및 펀드 운영", "특수 REITs", "상업용 REITs", "주거용 REITs", ""}
    return {k: v for k, v in g.items() if isinstance(v, str) and v not in drop}


def panel(m, refresh=False):
    """업종별 월말 지표 DataFrame (MultiIndex 열: (지표, 업종))."""
    def fn():
        from bt2 import MIN_VAL
        stocks = B3.kr_full() if m == "KR" else B3.us_full()
        gm = groups(m)
        cols = [s for s in stocks if s in gm]
        close = pd.DataFrame({s: stocks[s]["Close"] for s in cols}).astype("float32")
        vol = pd.DataFrame({s: stocks[s]["Volume"] for s in cols}).astype("float32")
        allc = pd.DataFrame({s: d["Close"] for s, d in stocks.items()}).astype("float32")
        allv = pd.DataFrame({s: d["Volume"] for s, d in stocks.items()}).astype("float32")
        adv = (allc * allv).rolling(20, min_periods=15).mean()
        med = adv.median(axis=1).rolling(250, min_periods=20).mean()
        scale = (med / med.iloc[-250:].mean()).clip(upper=1.0)
        thr = MIN_VAL[m] * scale
        okall = adv.ge(thr, axis=0)
        tot = adv.where(okall).sum(axis=1)
        mret = np.log1p(allc.pct_change(fill_method=None).where(okall.shift(1, fill_value=False)).clip(-0.5, 1.0)).mean(axis=1)
        del allc, allv, okall
        dv = (close * vol).rolling(20, min_periods=15).mean().reindex(tot.index)
        close = close.reindex(tot.index)
        ok = dv.ge(thr, axis=0)
        r = np.log1p(close.pct_change(fill_method=None).where(ok.shift(1, fill_value=False)).clip(-0.5, 1.0))
        ma200 = close.rolling(200, min_periods=160).mean()
        hi = close.rolling(252, min_periods=200).max()
        nh = (close >= hi * 0.999).rolling(20).max().astype(bool)
        g = pd.Series(gm)
        out = {}
        for name in sorted(set(gm[c] for c in cols)):
            cs = [c for c in cols if gm[c] == name]
            okg = ok[cs]
            n = okg.sum(axis=1)
            out[("n", name)] = n
            out[("ret", name)] = r[cs].mean(axis=1) - mret                   # 일별 시장 대비 log 수익
            out[("above200", name)] = ((close[cs] > ma200[cs]) & okg).sum(axis=1) / n.clip(lower=1)
            out[("nh", name)] = (nh[cs] & okg).sum(axis=1) / n.clip(lower=1)
            out[("share", name)] = dv[cs].where(okg).sum(axis=1) / tot
        d = pd.DataFrame(out)
        d[("ret", "_")] = 0
        me = d.index.to_series().groupby(d.index.to_period("M")).max()
        cum = d["ret"].fillna(0).clip(-0.3, 0.3).cumsum()
        res = {"n": d["n"].loc[me], "above200": d["above200"].loc[me], "nh": d["nh"].loc[me], "cum": cum.loc[me]}
        sh = d["share"]
        base = sh.shift(20).rolling(750, min_periods=500).median()
        res["share_ratio"] = (sh / base).loc[me]
        return {k: v.set_axis(v.index.to_period("M")) for k, v in res.items()}
    return NT._cache(f"narr_cases_panel_{m}", fn, refresh)


def analyze(m):
    p = panel(m)
    valid = p["n"] >= 5
    cum = p["cum"].drop(columns="_", errors="ignore")
    r3, r6 = (cum - cum.shift(3)).where(valid), (cum - cum.shift(6)).where(valid)
    rk3, rk6 = r3.rank(axis=1, pct=True), r6.rank(axis=1, pct=True)
    lead = rk6 >= 0.9
    fut6 = (cum.shift(-6) - cum).where(valid)
    # 다음 6개월 안에 주도가 됨 (지금은 주도 아님)
    becomes = pd.concat([lead.shift(-k) for k in range(1, 7)]).groupby(level=0).max().reindex(lead.index).fillna(False)
    becomes = becomes.where(~lead & valid)
    # 사례
    prev = lead.shift(1).rolling(6, min_periods=6).max()
    start = lead & (prev == 0)
    cases = [(d, g) for d in start.index for g in start.columns if start.loc[d, g]]
    a200 = p["above200"].where(valid)
    sig = {
        "P1 초기 모멘텀": (rk3 >= 0.7) & (rk6 < 0.9),
        "P2 업종 안 폭 급증": (a200 - a200.shift(3)) >= 0.25,
        "P3 신고가 확산(20%+)": p["nh"].where(valid) >= 0.2,
        "P4 거래대금 확산(1.25~2배)": (p["share_ratio"] > 1.25) & (p["share_ratio"] <= 2),
        "거래대금 과열(2배+)": p["share_ratio"] > 2,
    }
    sig["P5 조합 (P1 & (P2|P3) & 과열 아님)"] = sig["P1 초기 모멘텀"] & (sig["P2 업종 안 폭 급증"] | sig["P3 신고가 확산(20%+)"]) & ~sig["거래대금 과열(2배+)"]
    per = NT.PER[m]
    base_all = becomes.stack().mean()
    rows = []
    for nm, s in sig.items():
        s = s.where(~lead & valid)
        r = {"신호": nm, "켜진 업종·월": int((s == 1).sum().sum())}
        for pn, lo, hi in per:
            sl = slice(pd.Period(f"{lo}-01", "M"), pd.Period(f"{hi}-12", "M"))
            on = becomes.loc[sl][s.loc[sl] == 1].stack()
            off = becomes.loc[sl][s.loc[sl] == 0].stack()
            fo = fut6.loc[sl][s.loc[sl] == 1].stack()
            ff = fut6.loc[sl][s.loc[sl] == 0].stack()
            r[pn] = f"{on.mean() * 100:.0f}% vs {off.mean() * 100:.0f}% | {fo.mean() * 100:+.1f}/{ff.mean() * 100:+.1f}" if len(on) >= 10 else "-"
        on = becomes[s == 1].stack()
        r["주도 될 확률 배수"] = round(on.mean() / base_all, 2) if len(on) else np.nan
        rows.append(r)
    print(f"\n### {m}: 선행 신호 → 6개월 안 주도 섹터 될 확률 (신호 켜짐 vs 꺼짐) | 다음 6개월 시장 대비 수익% (켜짐/꺼짐)")
    print(f"평소 확률 {base_all * 100:.1f}%, 업종 수 {valid.sum(axis=1).median():.0f}")
    print(pd.DataFrame(rows).to_string(index=False))
    # 사례집: 주도 시작 시점 3개월 전 신호 상태
    rows = []
    for d, g in cases:
        if d < pd.Period("1993-01", "M"):
            continue
        b = d - 3
        if b not in rk3.index:
            continue
        rows.append({"시작": str(d), "업종": g, "6개월 상대%": round(float(r6.loc[d, g]) * 100),
                     "이후 6개월%": round(float(fut6.loc[d, g]) * 100) if pd.notna(fut6.loc[d, g]) else None,
                     "3개월 전 P1": bool(sig["P1 초기 모멘텀"].loc[b, g]), "P2": bool(sig["P2 업종 안 폭 급증"].loc[b, g]),
                     "P3": bool(sig["P3 신고가 확산(20%+)"].loc[b, g]), "거래대금 배수": round(float(p["share_ratio"].loc[b, g]), 2) if pd.notna(p["share_ratio"].loc[b, g]) else None})
    cs = pd.DataFrame(rows)
    cs.to_csv(NT.ROOT / "results" / "backtest" / f"leader_cases_{m}.csv", index=False, encoding="utf-8-sig")
    big = cs[cs["6개월 상대%"] >= (40 if m == "KR" else 30)].sort_values("시작")
    print(f"\n### {m} 큰 주도 사례 (6개월 시장 대비 +{40 if m == 'KR' else 30}% 이상) {len(big)}건 중 최근 40 — 3개월 전 신호")
    print(big.tail(40).to_string(index=False))
    print(f"3개월 전 신호 비율 (큰 사례): P1 {big['3개월 전 P1'].mean():.0%}, P2 {big['P2'].mean():.0%}, P3 {big['P3'].mean():.0%}")
    # 현재
    last = rk3.index[-1]
    cur = pd.DataFrame({k: v.loc[last] for k, v in sig.items()}).astype(float)
    cur["3개월 상대%"] = (r3.loc[last] * 100).round(1)
    cur["6개월 상대%"] = (r6.loc[last] * 100).round(1)
    cur["주도 중"] = lead.loc[last]
    cur = cur[(cur.iloc[:, :6].sum(axis=1) > 0) | cur["주도 중"]].sort_values("3개월 상대%", ascending=False)
    print(f"\n### {m} 현재 ({last}) 신호 켜진 업종")
    print(cur.to_string())
    cur.to_csv(NT.ROOT / "results" / "backtest" / f"leader_signals_now_{m}.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    for m in [a for a in sys.argv[1:] if a in ("KR", "US")] or ["KR", "US"]:
        analyze(m)
