"""거시 지표 수집 (FRED 는 이 PC 에서 403 이라 원 출처에서 받음). data/bt/macro.pkl 캐시.

모든 지표는 '그날 실제로 알 수 있었던 값'이 되도록 발표 시차만큼 늦춰서 일별로 펼친다 (macro_daily).
- 시장 지표(야후, 일별): 미 3개월물(^IRX) 1960~, 10년물(^TNX) 1962~, 달러지수(DX-Y.NYB) 1971~, 원/달러(KRW=X)
  → 하루 늦춤
- 시카고 연준 금융여건지수 NFCI (주간 1971~, 위험·신용·레버리지 하위지수) → 금요일 기준, 다음 주 수요일 발표 → 7일 늦춤
- 미 노동통계국(BLS) 실업률 1948~, 소비자물가(CPI-U 원계열) 1913~ → 해당 월 다음 달 첫째 주 발표 → 월말 + 10일
- OECD 경기선행지수 CLI (미국 1960~, 한국 1990~) → 약 6주 뒤 발표 → 월말 + 45일
한계: NFCI·CLI 는 과거 값이 나중에 수정된다(당시 실제 발표값이 아님). 실업률·CPI 원계열·시장 지표는 수정이 거의 없다.
"""
import io
import pickle
import sys
import time

import numpy as np
import pandas as pd
import requests

from bt_data import BT

H = {"User-Agent": "Mozilla/5.0"}
P = BT / "macro.pkl"


def _get(url, **kw):
    for k in range(4):
        try:
            r = requests.get(url, headers=H, timeout=60, **kw)
            if r.status_code == 200:
                return r
        except Exception:
            pass
        time.sleep(2 + 3 * k)
    raise RuntimeError("받기 실패: " + url)


def yahoo():
    import yfinance as yf
    out = {}
    for s in ["^IRX", "^TNX", "DX-Y.NYB", "KRW=X", "CL=F", "HG=F", "GC=F"]:
        d = yf.download(s, period="max", progress=False, auto_adjust=False)["Close"].squeeze().dropna()
        out[s] = d[d > 0]
    return out


def nfci():
    d = pd.read_csv(io.StringIO(_get("https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv").text))
    d.index = pd.to_datetime(d.iloc[:, 0], format="%m/%d/%Y")
    return d.iloc[:, 1:].astype(float)


def oecd_cli(cc):
    u = (f"https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/{cc}.M.LI...AA...H"
         f"?startPeriod=1955-01&format=csvfilewithlabels")
    d = pd.read_csv(io.StringIO(_get(u).text))
    s = pd.Series(d["OBS_VALUE"].values, index=pd.PeriodIndex(d["TIME_PERIOD"], freq="M")).sort_index()
    return s[~s.index.duplicated()]


def bls(series, y0):
    """BLS 공개 API v1 (키 없음, 하루 25회 제한 -> 시리즈별로 따로 캐시)."""
    cp = BT / f"bls_{series}.pkl"
    if cp.exists() and "--refresh" not in sys.argv:
        return pickle.loads(cp.read_bytes())
    rows = []
    y = y0
    while y <= pd.Timestamp.today().year:
        r = requests.post("https://api.bls.gov/publicAPI/v1/timeseries/data/",
                          json={"seriesid": [series], "startyear": str(y), "endyear": str(y + 9)}, headers=H, timeout=60)
        for x in r.json()["Results"]["series"][0]["data"]:
            try:
                v = float(x["value"])          # 2025년 셧다운 달은 '-'
            except ValueError:
                continue
            if x["period"].startswith("M") and x["period"] != "M13":
                rows.append((pd.Period(f"{x['year']}-{x['period'][1:]}", "M"), v))
        y += 10
        time.sleep(1)
    s = pd.Series(dict(rows)).sort_index()
    cp.write_bytes(pickle.dumps(s))
    return s


def collect():
    if P.exists() and "--refresh" not in sys.argv:
        return pickle.loads(P.read_bytes())
    m = {"yahoo": yahoo(), "nfci": nfci(), "cli_us": oecd_cli("USA"), "cli_kr": oecd_cli("KOR"),
         "unrate": bls("LNS14000000", 1948), "cpi": bls("CUUR0000SA0", 1950)}
    P.write_bytes(pickle.dumps(m))
    return m


def _monthly_to_daily(s, lag_days, cal):
    """월별 값을 (월말 + lag_days) 부터 쓸 수 있게 일별로 펼침."""
    avail = s.index.to_timestamp(how="end").normalize() + pd.Timedelta(days=lag_days)
    x = pd.Series(s.values, index=avail)
    return x.reindex(cal.union(x.index)).ffill().reindex(cal)


def macro_daily(cal=None):
    """일별 거시 상태표 (그날 알 수 있었던 값만). 컬럼 설명은 FEATS 참조."""
    m = collect()
    y = m["yahoo"]
    if cal is None:
        cal = pd.bdate_range("1962-01-01", pd.Timestamp.today())
    lag1 = lambda s: s.reindex(cal.union(s.index)).ffill().shift(1).reindex(cal)   # noqa: E731
    irx, tnx = lag1(y["^IRX"]), lag1(y["^TNX"])
    f = pd.DataFrame(index=cal)
    # 금리·커브
    f["curve"] = tnx - irx                                   # 10년 - 3개월 (%p)
    f["curve_inv"] = (f["curve"] < 0).astype(float)
    f["irx_chg6"] = irx - irx.shift(126)                     # 단기금리 6개월 변화 (연준 인상/인하 대용)
    f["tnx_chg6"] = tnx - tnx.shift(126)
    # 달러
    dx = lag1(y["DX-Y.NYB"])
    f["dxy_mom6"] = dx / dx.shift(126) - 1
    krw = lag1(y["KRW=X"])
    f["krw_mom6"] = krw / krw.shift(126) - 1                 # + = 원화 약세
    # 원자재
    oil = lag1(y["CL=F"])
    f["oil_yoy"] = oil / oil.shift(252) - 1
    cg = lag1(y["HG=F"]) / lag1(y["GC=F"])
    f["cu_au_mom6"] = cg / cg.shift(126) - 1                 # 구리/금 비율 6개월 변화 (경기 기대)
    # 금융여건 (주간, 7일 늦춤)
    n = m["nfci"].copy()
    n.index = n.index + pd.Timedelta(days=7)
    n = n.reindex(cal.union(n.index)).ffill(limit=30).reindex(cal)   # 발표 끊기면 NaN
    f["nfci"] = n["NFCI"]
    f["nfci_chg13"] = n["NFCI"] - n["NFCI"].shift(63)        # 약 3개월 변화
    f["nfci_credit"] = n["Credit"]
    f["nfci_risk"] = n["Risk"]
    # 실업률 (Sahm 규칙: 3개월 평균 - 직전 12개월 최저 3개월 평균)
    u = m["unrate"]
    u3 = u.rolling(3).mean()
    sahm = u3 - u3.shift(1).rolling(12).min()
    f["sahm"] = _monthly_to_daily(sahm, 10, cal)
    f["unrate_chg12"] = _monthly_to_daily(u - u.shift(12), 10, cal)
    # 물가
    c = m["cpi"]
    cy = c / c.shift(12) - 1
    f["cpi_yoy"] = _monthly_to_daily(cy, 10, cal)
    f["cpi_yoy_chg6"] = _monthly_to_daily(cy - cy.shift(6), 10, cal)
    # 경기선행지수 (수준 100 위/아래, 6개월 변화) -> 경기 국면 4개
    for k in ("us", "kr"):
        s = m[f"cli_{k}"]
        f[f"cli_{k}"] = _monthly_to_daily(s, 45, cal)
        f[f"cli_{k}_chg6"] = _monthly_to_daily(s - s.shift(6), 45, cal)
    return f


if __name__ == "__main__":
    m = collect()
    for k, v in m.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                print(k, kk, vv.index[0], "~", vv.index[-1], len(vv))
        else:
            print(k, v.index[0], "~", v.index[-1], len(v))
    f = macro_daily()
    print(f.dropna(how="all").describe().T.round(3).to_string())
