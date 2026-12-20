"""최대 기간 백데이터 (주도주 레이더 대규모 검증용). data/bt/ 에 캐시.

bt2_data(2004~, 현재 상장 종목만) 대비 확장한 것:
- 한국: 네이버 증권 차트 API, 1990-01~ 일봉. 현재 상장 + 2005년 이후 상장폐지 종목까지 포함한다.
  2005년 이전 폐지 종목은 네이버에 없다. 그래서 2005년 이후 구간만 생존편향이 없다.
  가격은 액면분할·병합만 반영된 값이다(배당 미반영). 정리매매 기간도 그대로 들어 있다.
- 미국: yfinance period=max, NASDAQ+NYSE+AMEX 현재 상장 종목(1962~).
  무료 소스로는 상장폐지 종목을 구할 수 없어 생존편향이 남는다.
- 지수: S&P500(1928~), 나스닥(1971~), 러셀2000(1987~), VIX(1990~), 미국 10년물(1962~),
  코스피(1990~), 코스닥(1996-07~).

사용법: python bt3_data.py   (처음 한 번 전체 수집. 이후 캐시 재사용, 갱신은 --refresh)
"""
import pickle
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

import data as D
from bt_data import BT, _dl

warnings.filterwarnings("ignore")
H = {"User-Agent": "Mozilla/5.0"}
NAVER = "https://api.stock.naver.com/chart/domestic/{kind}/{code}/day?startDateTime=198001010000&endDateTime=209912310000"
KR_DELIST_FROM = "2005-01-01"   # 이 날짜 이후 폐지 종목부터 네이버에 시세가 남아 있음
COLS = ["Open", "High", "Low", "Close", "Volume"]
REFRESH = "--refresh" in sys.argv


def _load(name, fn):
    p = BT / f"{name}.pkl"
    if p.exists() and not REFRESH:
        return pickle.loads(p.read_bytes())
    obj = fn()
    p.write_bytes(pickle.dumps(obj))
    return obj


def _naver(code, kind="item"):
    for k in range(4):
        try:
            r = requests.get(NAVER.format(kind=kind, code=code), headers=H, timeout=30)
            if r.status_code == 200:
                j = r.json()
                break
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    else:
        return None
    if not j:
        return None
    d = pd.DataFrame(j)
    d.index = pd.to_datetime(d["localDate"])
    d = d.rename(columns={"openPrice": "Open", "highPrice": "High", "lowPrice": "Low",
                          "closePrice": "Close", "accumulatedTradingVolume": "Volume"})[COLS].astype(float)
    d = d[d["Close"] > 0]
    # 옛 데이터는 시가·고가·저가가 0 인 날이 있다 -> 종가로 채움
    for c in ["Open", "High", "Low"]:
        d.loc[d[c] <= 0, c] = d["Close"]
    d["High"] = d[["High", "Open", "Close"]].max(axis=1)
    d["Low"] = d[["Low", "Open", "Close"]].min(axis=1)
    return d[~d.index.duplicated()].sort_index()


def kr_meta():
    """현재 상장 + 2005년 이후 상장폐지 종목 목록."""
    import FinanceDataReader as fdr

    def fn():
        cur = D.kr_listing()
        cur = cur[cur["Market"].isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])]
        a = pd.DataFrame({"code": cur["Code"], "name": cur["Name"],
                          "market": cur["Market"].replace("KOSDAQ GLOBAL", "KOSDAQ"), "delisted": pd.NaT})
        dl = fdr.StockListing("KRX-DELISTING")
        dl["DelistingDate"] = pd.to_datetime(dl["DelistingDate"])
        dl = dl[(dl["SecuGroup"] == "주권") & (dl["DelistingDate"] >= KR_DELIST_FROM)
                & dl["Market"].isin(["KOSPI", "KOSDAQ"]) & ~dl["Symbol"].isin(a["code"])]
        dl = dl.sort_values("DelistingDate").drop_duplicates("Symbol", keep="last")
        b = pd.DataFrame({"code": dl["Symbol"], "name": dl["Name"], "market": dl["Market"],
                          "delisted": dl["DelistingDate"], "reason": dl["Reason"]})
        m = pd.concat([a, b], ignore_index=True)
        m["spac"] = m["name"].str.contains("스팩|기업인수목적", na=False)
        m["pref"] = m["code"].str[-1] != "0"   # 우선주 (코드 끝자리 5,7,9,K 등)
        return m.set_index("code")
    return _load("kr_meta_full", fn)


def kr_full():
    """{종목코드: OHLCV DataFrame} 1990~, 상폐 포함 (네이버)."""
    def fn():
        meta = kr_meta()
        codes = meta.index.tolist()
        out, miss = {}, []
        t0 = time.time()
        with ThreadPoolExecutor(4) as ex:
            for i, (c, d) in enumerate(zip(codes, ex.map(_naver, codes))):
                if d is not None and len(d) >= 60:
                    out[c] = d.astype("float32")
                else:
                    miss.append(c)
                if i % 250 == 0:
                    print(f"  KR {i}/{len(codes)} 받음 {len(out)} ({time.time() - t0:.0f}s)", flush=True)
        print("  KR 시세 없음:", len(miss), flush=True)
        return out
    return _load("kr_full", fn)


def us_full():
    """{티커: OHLCV} yfinance max, NASDAQ+NYSE+AMEX 현재 상장 종목."""
    import FinanceDataReader as fdr

    def fn():
        syms = set(D.us_listing()["Symbol"])
        try:
            amex = fdr.StockListing("AMEX")
            syms |= set(s for s in amex["Symbol"].astype(str) if s.isalpha() and s.isupper() and len(s) <= 5)
        except Exception as e:
            print("  AMEX 목록 실패:", e)
        syms = sorted(syms)
        print("  US 종목", len(syms), flush=True)
        return _dl(syms)
    return _load("us_full", fn)


def indices():
    def fn():
        out = {}
        for s in ["^GSPC", "^IXIC", "^RUT", "^VIX", "^TNX", "^NDX"]:
            x = _dl([s])
            if s in x:
                out[s.strip("^")] = x[s]
        for s in ["KOSPI", "KOSDAQ"]:
            out[s] = _naver(s, "index")
        return out
    return _load("idx_full", fn)


def summary():
    rows = []
    for nm, d in [("KR", kr_full()), ("US", us_full())]:
        s = pd.Series({k: v.index[0] for k, v in d.items()})
        rows.append((nm, len(d), s.min().date(), max(v.index[-1] for v in d.values()).date(),
                     s.dt.year.lt(2004).sum()))
    for r in rows:
        print("{} 종목 {} | {} ~ {} | 2004년 이전 시작 {}".format(*r))
    m = kr_meta()
    kr = kr_full()
    dl = m[m["delisted"].notna()]
    print("KR 상폐 종목: 목록", len(dl), "/ 시세 확보", dl.index.isin(list(kr)).sum())
    for k, v in indices().items():
        print("지수", k, v.index[0].date(), "~", v.index[-1].date())


if __name__ == "__main__":
    print("지수", len(indices()), flush=True)
    print("KR", len(kr_full()), flush=True)
    print("US", len(us_full()), flush=True)
    summary()
