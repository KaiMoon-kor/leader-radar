"""현재 지수 배분 규칙(CHANGELOG 2026-12-02)에 '고물가 상승' 조건을 넣어 보기. 원화 기준, 2005~.

고물가 상승 = 미국 CPI(원계열) 전년비 > 4% 이고 6개월 전보다 높음 (발표 시차 반영: 월말 + 10일, 하루 더 늦게 매매).
변형
  V1 고물가면 지수 부분 전부 미 단기국채(3개월물 수익, 원화 환산)
  V2 고물가면 레버리지 끔 (2배 -> 1배), 비중은 그대로
  V3 고물가면 대피 자산을 채권+방어섹터 대신 단기국채 (200일선 아래일 때만 영향)
  V4 V2 + V3
  V5 고물가면 지수 비중 절반, 나머지 단기국채
"""
import contextlib
import io

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt_final as F
import macro_data as M

D = F.D
pd.set_option("display.width", 250)


def setup_full(m):
    """D.setup 과 같되 한국은 네이버 코스피 가격지수 (야후 KODEX200 은 2007~2009 중반이 비어 있음)."""
    if m == "US":
        cal, risk, shelter, above, vix, v3, rv = D.setup(m)
        return cal, risk, shelter, above, vix, v3, D.BP.index_tr(m).reindex(cal).ffill()
    import bt3_data as B3
    s = B3.indices()["KOSPI"]["Close"].astype(float)
    cal = s.loc["2005-06-01":].index
    s = s.reindex(cal)
    px = D.px
    fr = px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    a = {t: px[t].reindex(cal).ffill().pct_change().fillna(0) for t in ("IEF", "XLP", "XLU", "XLV")}
    shelter = (1 + 0.5 * a["IEF"] + 0.5 * (a["XLP"] + a["XLU"] + a["XLV"]) / 3) * (1 + fr) - 1
    risk = s.pct_change().fillna(0)
    above = (s > s.rolling(200, min_periods=150).mean()).shift(1).fillna(False).astype(bool).values
    vix = px["^VIX"].reindex(cal).ffill().shift(2)
    v3 = px["^VIX3M"].reindex(cal).ffill().shift(2)
    return cal, risk, shelter, above, vix, v3, s


def build(m):
    cal, risk, shelter, above, vix, v3, s = setup_full(m)
    fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    ir = s.pct_change().fillna(0)
    lev = 2 * ir - 0.01 / 252
    r2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
    yr, mo = cal.year.values, cal.month.values
    th = F.D4.thrust_series(cal).shift(1).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
    use = dict(a=1, b=1, c=0, d=0, e=1, f=1) if m == "US" else dict(a=1, b=1, c=1, d=0, e=0, f=0, g=0)
    w, L = F.engine(above, vix.values, v3.values, th, yr, mo, {k: bool(v) for k, v in use.items()})
    if m == "KR":
        w = np.where((yr % 2 == 0) & (mo <= 9), w * 0.5, w)
    irx = M.collect()["yahoo"]["^IRX"].reindex(cal).ffill() / 100 / 252
    tb = (1 + irx) * (1 + fr) - 1                       # 미 단기국채, 원화 환산
    cpi = M.collect()["cpi"]
    cy = cpi / cpi.shift(12) - 1
    infl = M._monthly_to_daily(((cy > 0.04) & (cy - cy.shift(6) > 0)).astype(float), 10, cal).shift(1).fillna(0).values > 0
    return cal, risk, r2, shelter, tb, w, L, infl


def variants(m):
    cal, risk, r2, sh, tb, w, L, infl = build(m)
    port = lambda w_, L_, sh_: F.port(cal, risk, r2, sh_, w_, L_)   # noqa: E731
    out = {"현재 규칙": port(w, L, sh)}
    out["V1 고물가면 전부 단기국채"] = port(np.where(infl, 0, w), L, pd.Series(np.where(infl, tb, sh), index=cal))
    out["V2 고물가면 레버리지 끔"] = port(w, np.where(infl, 1, L), sh)
    sh3 = pd.Series(np.where(infl, tb, sh), index=cal)
    out["V3 고물가면 대피 자산=단기국채"] = port(w, L, sh3)
    out["V4 = V2 + V3"] = port(w, np.where(infl, 1, L), sh3)
    out["V5 고물가면 비중 절반"] = port(np.where(infl, w * 0.5, w), L, sh3)
    return out, infl, cal


def main():
    for m in ("US", "KR"):
        res, infl, cal = variants(m)
        rows = []
        for nm, r in res.items():
            x = {"규칙": nm}
            for pn, lo, hi in D.BP.PERIODS:
                e = (1 + r.loc[lo:hi]).cumprod()
                mm = D.BP.metrics(e / e.iloc[0])
                x[pn] = f"{mm['CAGR'] * 100:.1f}% ({mm['MDD'] * 100:.0f}%) {mm['샤프']}"
            rows.append(x)
        print(f"\n### {'미국 칸' if m == 'US' else '코스피 칸'} (원화)  칸 = 연수익 (MDD) 샤프 | 고물가 국면 비중 {infl.mean() * 100:.0f}%")
        print(pd.DataFrame(rows).to_string(index=False))
        # 국면별 일별 수익 비교
        r0 = res["현재 규칙"]
        print("고물가 국면 동안 현재 규칙 연율 수익: {:.1f}%  /  나머지 {:.1f}%".format(
            r0[infl].mean() * 252 * 100, r0[~infl].mean() * 252 * 100))


if __name__ == "__main__":
    main()
