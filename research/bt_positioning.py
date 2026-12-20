"""헤지펀드 포지션으로 '단기 바닥'을 알 수 있나 (CFTC 선물 포지션, 2006-06~).

Fundamental L/S Net Leverage(골드만 프라임북)는 비공개라 공개 대용치를 쓴다.
NAAIM 노출 지수는 공개분이 2024-02~ 뿐이라 제외 (전체는 회원 전용).

지표: CFTC 금융선물 보고서(TFF), E-mini S&P500
  - 레버리지 펀드(헤지펀드·CTA) 순포지션 / 미결제약정
  - 자산운용사(연기금·뮤추얼) 순포지션 / 미결제약정 (참고)
  화요일 기준, 금요일 장 마감 후 발표 -> 다음 월요일 종가부터 사용 (미래 정보 없음).
  '극단': 직전 3년(156주) 중 하위 10% (= 가장 비관적으로 포지션을 줄였을 때).

검증 1  극단 신호 뒤 S&P500·코스피 1·3개월 수익률 vs 평소, 그리고 하락장(200일선 아래)에서의 평소와 비교.
         신호가 몰리므로 8주 이상 떨어진 첫 신호만 '사건'으로 따로 센다.
검증 2  하락장 규칙(200일선 아래 -> 대피자산)에서 '최근 N주 안에 극단 신호가 있었으면 지수를 일찍 다시 보유'.
         1배 지수 기준, 원화. 기간: 2006~14 / 2015~24 / 2025~.
"""
import contextlib
import io

import numpy as np
import pandas as pd
import requests

with contextlib.redirect_stdout(io.StringIO()):
    import bt_mkt_alloc as A
from bt_data import BT
import bt_portfolio as BP

PER = [("2006~14", "2006-06-01", "2014-12-31"), ("2015~24", "2015-01-01", "2024-12-31"),
       ("2025~", "2025-01-01", "2100-01-01"), ("전체", "2006-06-01", "2100-01-01")]


def cftc():
    p = BT / "cftc_tff_es.pkl"
    try:
        r = requests.get("https://publicreporting.cftc.gov/resource/gpe5-46if.json",
                         params={"$where": "market_and_exchange_names like 'E-MINI S&P 500%'", "$limit": 5000,
                                 "$order": "report_date_as_yyyy_mm_dd"}, timeout=120)
        d = pd.DataFrame(r.json())
        d.to_pickle(p)
    except Exception:
        d = pd.read_pickle(p)
    d["date"] = pd.to_datetime(d["report_date_as_yyyy_mm_dd"])
    num = lambda c: pd.to_numeric(d[c], errors="coerce")
    oi = num("open_interest_all")
    out = pd.DataFrame({"lev": ((num("lev_money_positions_long") - num("lev_money_positions_short")) / oi).values,
                        "am": ((num("asset_mgr_positions_long") - num("asset_mgr_positions_short")) / oi).values},
                       index=d["date"].values).groupby(level=0).last().sort_index()
    out.index = out.index + pd.Timedelta(days=6)      # 화요일 기준 -> 다음 월요일부터 사용
    return out


def pct_rank(s, win=156):
    return s.rolling(win, min_periods=104).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)


def fwd_table(px, above, sig, label):
    c = px.dropna()
    f1 = c.shift(-21) / c - 1
    f3 = c.shift(-63) / c - 1
    wk = sig.reindex(c.index, method="ffill")            # 주간 값을 일간에 펼침
    days = c.index[c.index.to_series().dt.isocalendar().week.ne(c.index.to_series().shift(1).dt.isocalendar().week)]
    w = pd.DataFrame({"f1": f1.reindex(days), "f3": f3.reindex(days), "sig": wk.reindex(days),
                      "bear": ~pd.Series(above, index=c.index).reindex(days).astype(bool)}).dropna(subset=["f1"])
    ev, last = [], None
    for d in w.index[w["sig"] == True]:
        if last is None or (d - last).days > 56:
            ev.append(d)
        last = d
    w["event"] = w.index.isin(ev)
    print(f"\n--- {label}")
    for pn, lo, hi in PER:
        x = w.loc[lo:hi]
        if x.empty:
            continue
        def s(m):
            y = x[m]
            return f"{len(y):>4}주 1개월 {y['f1'].mean():+5.1%} 3개월 {y['f3'].mean():+5.1%} (3개월 플러스 {(y['f3'] > 0).mean():.0%})" if len(y) else "   없음"
        print(f"  {pn}")
        print(f"    평소 전체        {s(x['f1'].notna())}")
        print(f"    하락장 평소      {s(x['bear'])}")
        print(f"    극단 신호        {s(x['sig'] == True)}")
        print(f"    극단 & 하락장    {s((x['sig'] == True) & x['bear'])}")
        print(f"    사건(첫 신호)    {s(x['event'])}   날짜: {', '.join(d.strftime('%y-%m') for d in x.index[x['event']])}")
    return w


def rule_test(m, sig_daily):
    cal, risk, shelter, above, *_ = A.D.setup(m)
    fr = A.D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
    ir = A.D.BP.index_tr(m).reindex(cal).ffill().pct_change().fillna(0)
    ir = (1 + ir) * (1 + fr) - 1 if m == "US" else ir                  # 원화 기준
    sh = pd.Series(shelter, index=cal).fillna(0)
    ab = pd.Series(above, index=cal).shift(1).fillna(False).astype(bool)  # 전날 판단으로 오늘 보유
    sg = sig_daily.reindex(cal, method="ffill").fillna(False).astype(bool)
    print(f"\n=== 검증 2: {'미국 S&P500' if m == 'US' else '코스피'} 1배, 원화  (연수익 / 최대낙폭 / 샤프)")
    for lab, n in [("지수 계속 보유", None), ("현재: 200일선 아래 대피", 0), ("+ 신호 후 4주 지수", 20),
                   ("+ 신호 후 8주 지수", 40), ("+ 신호 후 13주 지수", 63)]:
        if n is None:
            hold = pd.Series(True, index=cal)
        else:
            recent = sg.astype(int).rolling(n, min_periods=1).max().astype(bool) if n else pd.Series(False, index=cal)
            hold = ab | recent.shift(1).fillna(False).astype(bool)
        r = pd.Series(np.where(hold, ir, sh), index=cal)
        eq = (1 + r).cumprod()
        cells = []
        for pn, lo, hi in PER:
            e = eq.loc[lo:hi]
            mm = BP.metrics(e / e.iloc[0])
            cells.append(f"{mm['CAGR'] * 100:5.1f}% {mm['MDD'] * 100:4.0f}% {mm['샤프']:.2f}")
        print(f"  {lab:20s}", " | ".join(cells), f"  지수 보유 {hold.loc['2006-06':].mean():.0%}")


def main():
    c = cftc()
    c["lev_p"], c["am_p"] = pct_rank(c["lev"]), pct_rank(c["am"])
    print(f"CFTC 주간 {len(c)}개, {c.index[0]:%Y-%m} ~ {c.index[-1]:%Y-%m}")
    print(f"현재: 레버리지 펀드 순포지션 {c['lev'].iloc[-1]:+.1%} (3년 백분위 {c['lev_p'].iloc[-1]:.0%}), "
          f"자산운용사 {c['am'].iloc[-1]:+.1%} (백분위 {c['am_p'].iloc[-1]:.0%})")
    cal_us, _, _, ab_us, *_ = A.D.setup("US")
    cal_kr, _, _, ab_kr, *_ = A.D.setup("KR")
    spx = A.D.BP.index_tr("US").reindex(cal_us).ffill()
    ks = A.D.BP.index_tr("KR").reindex(cal_kr).ffill()
    for col, nm in (("lev_p", "레버리지 펀드"), ("am_p", "자산운용사")):
        sig = (c[col] <= 0.10).where(c[col].notna())
        print(f"\n================ 검증 1: {nm} 순포지션 3년 하위 10% ================")
        fwd_table(spx, ab_us, sig, "S&P500")
        fwd_table(ks, ab_kr, sig, "코스피")
    sig = (c["lev_p"] <= 0.10).fillna(False)
    rule_test("US", sig)
    rule_test("KR", sig)


if __name__ == "__main__":
    main()
