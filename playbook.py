"""지수 배분 규칙 (2026-12-02 변경, 근거: bt_dip*.py, bt_kosdaq.py, bt_yearcycle.py, bt_final.py, bt_mkt_alloc.py).

계좌를 미국 S&P500 · 코스피 · 코스닥 세 칸에 1/3씩 (매년 1월 첫 거래일에 다시 맞춤). 각 칸의 지수 부분:

미국 S&P500 (배당 반영 SPY 종가 기준. 개별주 매수 보류는 S&P500 지수 기준 — data.stock_gate)
  200일선 위            : 지수 전부. 홀수해 2배, 짝수해 1배 (2026-12-24 에 뺐다가 같은 날 사용자 지시로 되돌림. 근거: full_rules.py, 주의점: election_cycle.py)
  200일선 아래 (하락장) : 전부 대피 자산 (미국 중기채 IEF 50% + 방어섹터 XLP·XLU·XLV 50%)
    VIX 30 이상 마감    : 지수 1/3 (1배)
    1/3 이후 시장 폭 급반등(상승 종목 비율 10일 평균이 40% 아래 -> 10일 안에 61.5% 위) : 지수 전부
코스피 (레버리지 없음)
  200일선 위 : 지수 전부 / 아래 : 대피 -> VIX 30 이상 1/3 -> VIX < 0.95×VIX3M 이면 2/3 -> 회복 시 전부
  짝수해 1~9월 : 위에서 정한 지수 비중의 절반만
코스닥 (200일선·VIX 안 씀)
  11~4월 보유, 5~10월 대피. 짝수해 1~9월 대피. 홀수해 2배 / 짝수해(11~12월) 1배

고물가 상승 (2026-12-20 추가, 근거: macro_index.py)
  미국 CPI 전년비 > 4% 이고 6개월 전보다 높으면 미국·코스피 칸의 지수 부분을 전부 미국 단기국채(SGOV·BIL)로.
  코스닥 칸은 달력 규칙 그대로 (검증 안 함). CPI 는 노동통계국 API, 실패하면 track/cpi.json 에 남은 마지막 값.

코스닥 개별주도 코스닥 칸이 지수를 보유하는 기간에만 새로 산다 (v6.4, kosdaq_hold. 근거: improve_rules.py)
판정은 매일 지수 기록에서 다시 계산 (상태 저장 없음). 종가 판정 -> 다음 거래일에 실행.
코스피는 장 마감(15:30) 때 그날 미국 VIX 를 모르므로 한국 날짜보다 앞선 미국 VIX 를 쓴다.
"""
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = ("상승장", "조정", "하락장")
EMOJI = {"상승장": "🟢", "조정": "🟡", "하락장": "🔴"}
MAIN = {"US": ("SPY", "S&P500"), "KR": ("KOSPI", "코스피")}
SHELTER = "미국 중기채(IEF) 50% + 미국 방어섹터(XLP·XLU·XLV) 50%"
SHELTER_NOTE = "국내 상장 ETF로 대신할 때는 환노출형만. 이름에 (H)가 붙은 환헤지형은 달러 효과가 없어 제외."
TBILL = "미국 단기국채 (SGOV·BIL)"
US_ODD_2X = True         # 미국 칸 홀수해 2배 (False 면 항상 1배). 코스닥 홀수해 2배는 별도
CPI_FILE = Path(__file__).parent / "track" / "cpi.json"
SLEEVES = {"US": "미국 S&P500", "KS": "코스피", "KQ": "코스닥"}
PRODUCTS = {"US": ("S&P500 1배 (SPY·VOO)", "S&P500 2배 (SSO)"),
            "KS": ("코스피200 1배 (KODEX 200)", "코스피200 2배 (KODEX 레버리지)"),
            "KQ": ("코스닥150 1배 (KODEX 코스닥150)", "코스닥150 2배 (KODEX 코스닥150레버리지)")}


def stage(info: dict):
    """regime index info {'above50','above200'} -> 국면."""
    if not info or info.get("above200") is None:
        return None
    if not info["above200"]:
        return "하락장"
    return "상승장" if info.get("above50") else "조정"


def stages(regime: dict) -> dict:
    out = {}
    for m, (k, _) in MAIN.items():
        out[m] = stage(((regime.get(m) or {}).get("index") or {}).get(k) or (regime.get(m) or {}).get(k))
    return out


def even_year_caution(d: date | None = None) -> bool:
    d = d or date.today()
    return d.year % 2 == 0 and d.month <= 9


def _closed(d, m):
    """주말, 1월 1일, 한국 연말 휴장일(그해 마지막 평일). 명절 등 다른 휴장일은 연·월 판단에 영향이 거의 없어 넣지 않음."""
    if d.weekday() >= 5 or (d.month == 1 and d.day == 1):
        return True
    if m == "KR" and d.month == 12:
        e = pd.Timestamp(d.year, 12, 31)
        while e.weekday() >= 5:
            e -= timedelta(days=1)
        return (d.month, d.day) == (e.month, e.day)
    return False


def next_day(d, m="US"):
    """판정일 다음 거래일 — 실행일 기준 연·월 판단용."""
    d = pd.Timestamp(d) + timedelta(days=1)
    while _closed(d, m):
        d += timedelta(days=1)
    return d


def kosdaq_hold(d) -> bool:
    """실행일 d 가 코스닥 보유 기간인가 (11~4월, 짝수해 1~9월 제외). 지수 배분과 코스닥 개별주 매수가 같이 쓴다."""
    return d.month in (11, 12, 1, 2, 3, 4) and not (d.year % 2 == 0 and d.month <= 9)


def _episode(close):
    """마지막 날이 200일선 아래면 이번 하락 구간 시작 위치, 위면 None."""
    s200 = close.rolling(200, min_periods=150).mean()
    above = (close > s200).values
    if above[-1]:
        return None
    i = len(above) - 1
    while i > 0 and not above[i - 1]:
        i -= 1
    return i


def _index_part(close, vix, v3, use_s2, thrust=None):
    """하락장 단계: (지수 비중, 단계 이름, 근거 dict)."""
    e = _episode(close)
    if e is None:
        return 1.0, "평상시", {}
    start = close.index[e]
    v = vix.loc[vix.index >= start]
    hit = v[v >= 30]
    info = {"하락 시작": str(start.date())}
    if hit.empty:
        return 0.0, "대피", info
    t1 = hit.index[0]
    info["VIX 30"] = f"{t1.date()} ({hit.iloc[0]:.1f})"
    if thrust is not None:
        th = thrust.loc[thrust.index >= t1]
        if th.any():
            info["시장 폭 급반등"] = str(th[th].index[0].date())
            return 1.0, "급반등 복귀", info
    if use_s2:
        after = pd.concat([vix, v3], axis=1, keys=["v", "v3"]).loc[lambda x: x.index >= t1].dropna()
        ok = after[after["v"] < 0.95 * after["v3"]]
        if not ok.empty:
            info["공포 정상화"] = f"{ok.index[0].date()} (VIX {ok['v'].iloc[0]:.1f} < VIX3M {ok['v3'].iloc[0]:.1f}×0.95)"
            return 2 / 3, "공포 매수 2", info
    return 1 / 3, "공포 매수 1", info


def thrust_series(prices: dict):
    """미국 시장 폭 급반등 여부 (유동성 종목, 상승 비율 10일 지수이동평균)."""
    c = pd.DataFrame({s: d["Close"] for s, d in prices.items() if len(d) > 60})
    v = pd.DataFrame({s: d["Volume"] for s, d in prices.items() if len(d) > 60})
    liq = (c * v).rolling(20).mean() >= 20e6
    up, dn = ((c.diff() > 0) & liq).sum(axis=1), ((c.diff() < 0) & liq).sum(axis=1)
    ema = (up / (up + dn).clip(lower=1)).ewm(span=10, adjust=False).mean()
    return (ema > 0.615) & (ema.rolling(10).min() < 0.40)


def _cpi_fetch():
    """노동통계국 CPI-U 원계열 (CUUR0000SA0) 최근 3년 -> {'YYYY-MM': 값}."""
    import requests
    y = date.today().year
    r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/",
                      json={"seriesid": ["CUUR0000SA0"], "startyear": str(y - 2), "endyear": str(y)},
                      headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    out = {}
    for x in r.json()["Results"]["series"][0]["data"]:
        try:
            v = float(x["value"])                       # 셧다운 달은 '-'
        except ValueError:
            continue
        if x["period"].startswith("M") and x["period"] != "M13":
            out[f"{x['year']}-{x['period'][1:]}"] = v
    if len(out) < 19:
        raise ValueError("CPI 달 수 부족")
    return out


def inflation():
    """고물가 상승 판정. {'on': bool|None, 'month', 'yoy', 'yoy6', 'src'}. on=None 이면 판정 불가(규칙 적용 안 함)."""
    src = "노동통계국"
    try:
        cpi = _cpi_fetch()
        CPI_FILE.parent.mkdir(exist_ok=True)
        CPI_FILE.write_text(json.dumps(cpi, sort_keys=True), encoding="utf-8")
    except Exception:
        try:
            cpi, src = json.loads(CPI_FILE.read_text(encoding="utf-8")), "저장된 값"
        except Exception:
            return {"on": None, "src": "CPI 받기 실패"}
    s = pd.Series(cpi)
    s.index = pd.PeriodIndex(s.index, freq="M")
    s = s.sort_index()
    s = s.reindex(pd.period_range(s.index[0], s.index[-1], freq="M"))   # 빠진 달은 NaN (앞 값으로 채우지 않음)
    yoy = s / s.shift(12) - 1
    last = yoy.dropna().index[-1]
    y0, y6 = yoy[last], yoy.get(last - 6)
    if y6 is None or np.isnan(y6):
        return {"on": None, "src": "6개월 전 CPI 없음", "month": str(last)}
    return {"on": bool(y0 > 0.04 and y0 > y6), "month": str(last), "yoy": round(float(y0), 4),
            "yoy6": round(float(y6), 4), "src": src}


def sleeve_targets(spy, kospi, kosdaq, vix_df, thrust=None, infl=None):
    """세 칸의 목표 {i1: 지수1배, i2: 지수2배, sh: 대피, tb: 단기국채} (칸 안 비율) + 설명.
    infl: inflation() 결과. on 이면 미국·코스피 칸은 전부 단기국채."""
    vix, v3 = vix_df["^VIX"].dropna(), vix_df["^VIX3M"].dropna()
    out = {}
    # 미국
    d = next_day(spy.index[-1])
    w, step, info = _index_part(spy, vix, v3, use_s2=False, thrust=thrust)
    lev = 2.0 if (US_ODD_2X and d.year % 2 == 1 and (step == "평상시" or step == "급반등 복귀")) else 1.0
    out["US"] = dict(w=w, L=lev, step=step, info=info, asof=str(spy.index[-1].date()))
    # 코스피: 한국 날짜보다 앞선 미국 VIX 만
    kd = kospi.index[-1]
    w, step, info = _index_part(kospi, vix.loc[vix.index < kd], v3.loc[v3.index < kd], use_s2=True)
    d = next_day(kd, "KR")
    half = d.year % 2 == 0 and d.month <= 9
    if half and w > 0:
        info["짝수해 1~9월"] = "지수 비중 절반"
    out["KS"] = dict(w=w * (0.5 if half else 1.0), L=1.0, step=step, info=info, asof=str(kd.date()))
    # 코스닥: 달력
    qd = kosdaq.index[-1]
    d = next_day(qd, "KR")
    even_block = d.year % 2 == 0 and d.month <= 9
    hold = kosdaq_hold(d)
    why = ("11~4월 보유 기간" if hold else "짝수해 1~9월 대피" if even_block else "5~10월 대피")
    out["KQ"] = dict(w=1.0 if hold else 0.0, L=2.0 if (hold and d.year % 2 == 1) else 1.0,
                     step="보유" if hold else "대피", info={"달력": f"{d.year}년 {d.month}월 · {why}"}, asof=str(qd.date()))
    hot = bool(infl and infl.get("on"))
    for k, s in out.items():
        s["target"] = {"i1": round(s["w"] * (2 - s["L"]), 4), "i2": round(s["w"] * (s["L"] - 1), 4),
                       "sh": round(1 - s["w"], 4), "tb": 0.0}
        if hot and k in ("US", "KS"):
            s["target"] = {"i1": 0.0, "i2": 0.0, "sh": 0.0, "tb": 1.0}
            s["step"] = "고물가 대피"
            s["info"] = {**s["info"], "고물가 상승": f"CPI {infl['month']} 전년비 {infl['yoy'] * 100:.1f}%"
                                                  f" (6개월 전 {infl['yoy6'] * 100:.1f}%)"}
        s["name"] = SLEEVES[k]
        s["products"] = PRODUCTS[k]
        s["text"] = describe(k, s)
    return out


def describe(k, s):
    t = s["target"]
    parts = []
    if t["i2"] > 0:
        parts.append(f"지수 2배 {t['i2']:.0%}")
    if t["i1"] > 0:
        parts.append(f"지수 1배 {t['i1']:.0%}")
    if t["sh"] > 0:
        parts.append(f"대피 {t['sh']:.0%}")
    if t.get("tb", 0) > 0:
        parts.append(f"단기국채 {t['tb']:.0%}")
    return " · ".join(parts) or "—"


def rebalance_date(today: date | None = None) -> date | None:
    """연 1회 재조정 날(1월 첫 거래일). 한국 마지막 거래일부터 그날까지만 날짜를 돌려주고, 아니면 None.
    알림은 장 마감 뒤에 오므로 전날(연말)부터 알려야 첫 거래일에 맞춰 매매할 수 있다."""
    t = pd.Timestamp(today or date.today())
    first = next_day(pd.Timestamp(t.year if t.month == 1 else t.year + 1, 1, 1), "KR")
    last = pd.Timestamp(first.year - 1, 12, 31)          # 한국 그해 마지막 거래일
    while _closed(last, "KR"):
        last -= timedelta(days=1)
    return first.date() if last <= t <= first else None


def rebalance_due(today: date | None = None) -> bool:
    return rebalance_date(today) is not None


def actions(m: str, st: str) -> list[str]:
    """국면 설명 (사이트 '자세히'용). 실제 비중은 sleeve_targets."""
    if st == "하락장":
        a = [f"지수 부분: 전부 {SHELTER} → VIX 30 이상이면 지수 1/3 다시 매수",
             "보유 개별주: 손절선·거래량 실린 50일선 이탈 규칙 그대로 (일괄 매도 안 함)"]
        a.append("신규 개별주: 매수 중단 (지수 약세 보류)" if m == "US" else "신규 개별주: 1회 리스크 절반")
        a.append(f"복귀: {MAIN[m][1]} 지수가 200일선 위로 올라오면 지수 전부"
                 + (" (또는 시장 폭 급반등)" if m == "US" else ""))
        return a
    if st == "조정":
        if m == "US":
            return ["200일선 위라 지수 유지 (미국은 조정장에도 지수 수익이 좋았음)",
                    "신규 개별주: 매수 보류 (S&P500 이 50일선 위로 올라와 상승장이 되면 다시)",
                    "보유 종목 손절선 다시 확인"]
        return ["지수 비중은 규칙 그대로 (200일선 기준)",
                "참고: 코스피는 조정장 지수 수익이 나빴던 구간이 많음 (1991~2004, 2015~). 규칙 변경은 아님",
                "보유 종목 손절선 다시 확인"]
    if st == "상승장":
        return ["지수 유지", "신규 개별주: 신호 나오면 지수에서 빼서 매수"]
    return []


def transition(m: str, prev: str | None, cur: str | None) -> list[str]:
    """국면 전환 한 줄 알림 (텔레그램). 할 일은 지수 배분 변경 알림이 따로 알려준다."""
    if not prev or not cur or prev == cur:
        return []
    return [f"🚨 <b>{MAIN[m][1]} {prev} → {cur}</b>"]
