"""시세 데이터 수집 (미국: yfinance, 한국: FinanceDataReader) + 하루 단위 캐시."""
import datetime as dt
import pickle
import re
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
CACHE = Path(__file__).parent / "data" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
START = (dt.date.today() - dt.timedelta(days=760)).isoformat()


CLOSE_TIME = {"KR": ("Asia/Seoul", 15, 45), "US": ("America/New_York", 16, 15)}


def complete_bars(d, market):
    """장이 아직 안 끝났으면 오늘(진행 중) 봉을 뺀다. 장중 수동 실행 때 장중 가격을 종가로 쓰지 않게."""
    if d is None or len(d) == 0:
        return d
    tz, hh, mm = CLOSE_TIME[market]
    now = pd.Timestamp.now(tz=tz)
    if d.index[-1].date() == now.date() and (now.hour, now.minute) < (hh, mm):
        return d.iloc[:-1]
    return d


def _cached(name, fn):
    path = CACHE / f"{name}_{dt.date.today():%Y%m%d}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    obj = fn()
    path.write_bytes(pickle.dumps(obj))
    return obj


# ---------------- 한국 ----------------
def kr_listing():
    import FinanceDataReader as fdr

    def cached_csv():
        # FDR 은 KRX 가 알려준 '오늘' 날짜의 캐시 파일(GitHub)을 받는데, 그 파일이 몇 시간 늦게 올라와 404 가 난다.
        # -> 오늘부터 거꾸로 가장 최근에 올라온 날짜 파일을 직접 받는다 (시세는 따로 받으므로 하루 전 목록이면 충분).
        base = "https://raw.githubusercontent.com/FinanceData/fdr_krx_data_cache/refs/heads/master/data/listing/krx"
        for back in range(0, 10):
            d = (dt.date.today() - dt.timedelta(days=back)).isoformat()
            try:
                df = pd.read_csv(f"{base}/{d}.csv", index_col=0,
                                 dtype={"Code": str, "Dept": str, "ChangeCode": str, "MarketId": str})
            except Exception:
                continue
            if len(df) > 1000:
                print("KRX 목록: 캐시 파일", d)
                return df.reset_index(drop=True)
        return None

    def load():
        df = None
        for k in range(2):
            try:
                df = fdr.StockListing("KRX")
                if len(df) > 1000:
                    break
            except Exception as e:
                print("KRX 목록 오류:", repr(e)[:120])
            df = cached_csv()
            if df is not None:
                break
            print(f"KRX 목록 재시도 {k + 1}")
            time.sleep(30)
        if df is None or len(df) <= 1000:
            raise RuntimeError("한국 종목 목록 수신 실패 - 이전 사이트 유지")
        df = df[df["Market"].isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])]
        df = df[df["Code"].str.endswith("0")]            # 우선주 제외
        df = df[~df["Name"].str.contains("스팩|리츠|ETN")]
        df["Industry"] = df["Code"].map(kr_sectors())
        return df
    return _cached("kr_listing", load)


WICS_CODES = ["G1010", "G1510", "G1520", "G1530", "G1540", "G1550", "G1560", "G2010", "G2020",
              "G2030", "G2040", "G2050", "G2060", "G2070", "G2080", "G2510", "G2520", "G2530",
              "G2550", "G2560", "G3010", "G3020", "G3030", "G3510", "G3520", "G3530", "G4010",
              "G4020", "G4030", "G4040", "G4050", "G4510", "G4520", "G4530", "G4535", "G4540",
              "G5010", "G5020", "G5510"]


def kr_sectors():
    """WICS 업종 분류 {종목코드: 업종명} (wiseindex.com)."""
    import requests

    import json
    snap = Path(__file__).parent / "track" / "kr_sectors.json"   # 마지막 성공값 (커밋됨, 사이트 장애 대비)

    def fallback(why):
        print("WICS 업종 수신 실패:", why, "-> 저장된 이전 분류 사용")
        return json.loads(snap.read_text(encoding="utf-8")) if snap.exists() else {}

    def load():
        H = {"User-Agent": "Mozilla/5.0"}
        day = None
        for back in range(1, 10):
            d = (dt.date.today() - dt.timedelta(days=back)).strftime("%Y%m%d")
            try:
                r = requests.get(f"https://www.wiseindex.com/Index/GetIndexComponets?ceil_yn=0&dt={d}&sec_cd=G45",
                                 headers=H, timeout=20)
            except Exception as e:
                return fallback(repr(e)[:100])
            if r.ok and r.json().get("list"):
                day = d
                break
        if day is None:
            return fallback("최근 9일 데이터 없음")
        out, fails = {}, 0
        for code in WICS_CODES:
            try:
                r = requests.get(f"https://www.wiseindex.com/Index/GetIndexComponets?ceil_yn=0&dt={day}&sec_cd={code}",
                                 headers=H, timeout=20)
                r.encoding = "utf-8"
                for it in r.json().get("list", []):
                    out[it["CMP_CD"]] = it["IDX_NM_KOR"].replace("WICS ", "")
            except Exception as e:
                fails += 1
                if fails >= 3:   # 사이트가 느리면 39번 다 기다리다 실행 제한(40분)에 가까워진다 (2026-12-31 에 약 11분 지연)
                    return fallback(f"업종 {fails}개 실패 {repr(e)[:80]}")
        if len(out) < 1000:
            return fallback(f"분류 {len(out)}개뿐")
        snap.parent.mkdir(exist_ok=True)
        snap.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return out
    return _cached("kr_sectors", load)


def kr_daily(code, start):
    """한국 종목 일봉 (네이버). FinanceDataReader 는 늘 6000일을 요청하는데, 2026-12-31 부터 네이버가
    약 5000일 이상 요청을 403 으로 거부한다 -> 필요한 기간만 요청한다. 값·형식은 FDR 과 같다."""
    import requests
    days = (pd.Timestamp.today() - pd.Timestamp(start)).days
    n = min(3000, max(10, int(days * 5 / 7) + 15))
    r = requests.get("https://fchart.stock.naver.com/sise.nhn", timeout=20,
                     params={"timeframe": "day", "count": n, "requestType": 0, "symbol": code})
    r.raise_for_status()
    rows = [x.split("|") for x in re.findall(r'<item data="(.*?)" />', r.text)]
    if not rows:
        raise ValueError("빈 응답")
    d = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
    d["Date"] = pd.to_datetime(d["Date"], format="%Y%m%d")
    return d.set_index("Date").apply(pd.to_numeric).sort_index().loc[pd.Timestamp(start):]


def kr_prices(codes):
    def load():
        why = {}

        def one(c):
            try:
                return c, complete_bars(kr_daily(c, START), "KR")
            except Exception as e:
                why[c] = repr(e)[:120]
                return c, None
        out, todo = {}, list(codes)
        for k, workers in enumerate([8, 4, 2]):   # 일시적 수신 실패(빈 응답·차단) 대비: 못 받은 종목만 최대 2번 더
            if k:
                print(f"한국 가격 재시도 {k}: {len(todo)}종목 ({len(out)}/{len(codes)} 받음) {next(iter(why.values()), '')}")
                time.sleep(30)
            with ThreadPoolExecutor(workers) as ex:
                out.update({c: d for c, d in ex.map(one, todo) if d is not None and len(d) > 0})
            todo = [c for c in codes if c not in out]
            if len(todo) < 0.05 * len(codes):
                break
        if codes and len(out) < 0.5 * len(codes):
            raise RuntimeError(f"한국 가격 수신 실패: {len(out)}/{len(codes)}종목 - 이전 사이트 유지. {next(iter(why.values()), '')}")
        return out
    return _cached("kr_prices", load)


def kr_index():
    import FinanceDataReader as fdr
    def load():
        # FinanceDataReader 지수는 하루 늦게 갱신될 때가 있어, 그 뒤 날짜는 야후(^KS11·^KQ11)로 채운다
        out = {}
        for name, code, ysym in (("KOSPI", "KS11", "^KS11"), ("KOSDAQ", "KQ11", "^KQ11")):
            d = fdr.DataReader(code, START)[["Open", "High", "Low", "Close", "Volume"]]
            try:
                import yfinance as yf
                y = yf.download(ysym, start=(d.index[-1] - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                                auto_adjust=True, progress=False, multi_level_index=False)
                y = y[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                y = y[y.index > d.index[-1]]
                if len(y):
                    d = pd.concat([d, y])
            except Exception as e:
                print("코스피·코스닥 지수 보충 실패:", repr(e)[:100])
            out[name] = complete_bars(d, "KR")
        return out
    return _cached("kr_index", load)


# ---------------- 미국 ----------------
def us_listing():
    import FinanceDataReader as fdr

    def load():
        frames = []
        for m in ["NASDAQ", "NYSE"]:
            d = fdr.StockListing(m)
            d["Market"] = m
            frames.append(d)
        df = pd.concat(frames).drop_duplicates("Symbol")
        ok = df["Symbol"].astype(str).map(lambda s: bool(re.fullmatch(r"[A-Z]{1,5}", s)))
        df = df[ok]
        # 워런트/유닛/권리 제외
        df = df[~df["Name"].str.contains("Warrant|Unit|Right|Acquisition Corp", case=False, na=False)]
        return df
    return _cached("us_listing", load)


def us_prices(symbols):
    import yfinance as yf

    def load():
        out = {}
        symbols_ = list(symbols)
        for i in range(0, len(symbols_), 200):
            chunk = symbols_[i:i + 200]
            d = yf.download(chunk, start=START, auto_adjust=True, progress=False,
                            group_by="ticker", threads=True)
            for s in chunk:
                try:
                    x = complete_bars(d[s][["Open", "High", "Low", "Close", "Volume"]].dropna(), "US")
                    if len(x) > 0:
                        out[s] = x
                except Exception:
                    pass
        return out
    return _cached("us_prices", load)


def us_index():
    import yfinance as yf

    def load():
        d = yf.download(["SPY", "QQQ", "IWM"], start=START, auto_adjust=True,
                        progress=False, group_by="ticker")
        return {s: complete_bars(d[s].dropna(), "US") for s in ["SPY", "QQQ", "IWM"]}
    return _cached("us_index", load)


def stock_gate(asof):
    """미국 개별주 신규 매수 판정: S&P500 지수(^GSPC, 배당 미반영) 종가 vs 200일선. 백테스트(bt2/bt3)와 같은 지수.
    asof(종목 시세 날짜)까지만 쓴다. 지수에 그날 봉이 없으면 above200=None -> 확인될 때까지 매수 보류."""
    def load():
        import yfinance as yf
        try:
            c = yf.download("^GSPC", start=START, auto_adjust=False, progress=False, multi_level_index=False)["Close"].dropna()
        except Exception as e:
            print("S&P500 지수(야후) 실패:", repr(e)[:100])
            c = pd.Series(dtype=float)
        if not len(c) or c.index[-1] < pd.Timestamp(asof):
            import FinanceDataReader as fdr
            try:
                c = fdr.DataReader("US500", START)["Close"].dropna()
            except Exception as e:
                print("S&P500 지수(FDR) 실패:", repr(e)[:100])
        return c
    c = _cached(f"sp500_{asof}", load)
    c = c[c.index <= pd.Timestamp(asof)]
    out = {"name": "S&P500", "date": None, "close": None, "pct": None, "above200": None, "above50": None}
    if len(c) >= 200:
        ma = float(c.iloc[-200:].mean())
        ma50 = float(c.iloc[-50:].mean())
        out.update(date=str(c.index[-1].date()), close=float(c.iloc[-1]), pct=float(c.iloc[-1] / ma - 1),
                   pct50=float(c.iloc[-1] / ma50 - 1))
        if out["date"] == str(asof):
            out["above200"] = bool(c.iloc[-1] > ma)
            out["above50"] = bool(c.iloc[-1] > ma50)
    return out


def us_buy_ok(g) -> bool:
    """미국 개별주 신규 매수 가능: S&P500 지수가 상승장(200일선·50일선 모두 위)일 때만 (v6.5, config.US_BUY_ONLY_BULL).
    조정장(200일선 위·50일선 아래)과 하락장은 보류. 확인 안 되면(None) 보류."""
    import config as C
    g = g or {}
    return g.get("above200") is True and (not C.US_BUY_ONLY_BULL or g.get("above50") is True)


def vix():
    """VIX·VIX3M 종가 (지수 배분 규칙용). 장중이면 오늘 값은 뺀다."""
    import yfinance as yf

    def load():
        d = yf.download(["^VIX", "^VIX3M"], start=START, auto_adjust=True, progress=False)["Close"]
        return complete_bars(d.dropna(how="all"), "US")
    return _cached("vix", load)


def usdkrw():
    import FinanceDataReader as fdr
    return _cached("usdkrw", lambda: float(fdr.DataReader("USD/KRW", START)["Close"].dropna().iloc[-1]))


def us_market_caps(symbols):
    import yfinance as yf

    def one(s):
        try:
            return s, yf.Ticker(s).fast_info["market_cap"]
        except Exception:
            return s, None
    with ThreadPoolExecutor(8) as ex:
        return dict(ex.map(one, symbols))
