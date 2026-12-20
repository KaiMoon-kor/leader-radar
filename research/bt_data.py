"""백테스트용 장기 데이터 (yfinance, 수정주가). data/bt/ 에 캐시 (한 번 받으면 재사용)."""
import pickle
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
BT = Path(__file__).resolve().parent.parent / "data" / "bt"
BT.mkdir(parents=True, exist_ok=True)


def _dl(symbols, start=None):
    import yfinance as yf
    out = {}
    for i in range(0, len(symbols), 100):
        chunk = symbols[i:i + 100]
        kw = {"start": start} if start else {"period": "max"}
        d = yf.download(chunk, auto_adjust=True, progress=False, group_by="ticker", threads=True, **kw)
        for s in chunk:
            try:
                x = d[s][["Open", "High", "Low", "Close", "Volume"]].dropna()
                x = x[(x["Close"] > 0) & (x["High"] >= x["Low"])]
                if len(x) > 300:
                    out[s] = x.astype("float32")
            except Exception:
                pass
    return out


def load(name, fn):
    p = BT / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    obj = fn()
    p.write_bytes(pickle.dumps(obj))
    return obj


def us_stocks():
    import FinanceDataReader as fdr

    def fn():
        sp = fdr.StockListing("S&P500")["Symbol"].str.replace(".", "-", regex=False).tolist()
        return _dl(sp)
    return load("us_sp500", fn)


def kr_stocks():
    import data as D

    def fn():
        lst = D.kr_listing()
        lst = lst[lst["Marcap"] >= 3_000e8]
        syms = [c + (".KS" if m == "KOSPI" else ".KQ") for c, m in zip(lst["Code"], lst["Market"])]
        raw = _dl(syms)
        return {k.split(".")[0]: v for k, v in raw.items()}
    return load("kr_large", fn)


def index(sym):
    return load("idx_" + sym.strip("^"), lambda: _dl([sym])[sym])


def sectors():
    """종목 -> 업종 (현재 분류)."""
    import FinanceDataReader as fdr
    import data as D
    us = fdr.StockListing("S&P500")
    m = {s.replace(".", "-"): sec for s, sec in zip(us["Symbol"], us["Sector"])}
    m.update(D.kr_sectors())
    return m


if __name__ == "__main__":
    for nm, f in [("GSPC", lambda: index("^GSPC")), ("KS11", lambda: index("^KS11")),
                  ("US", us_stocks), ("KR", kr_stocks)]:
        x = f()
        print(nm, len(x) if isinstance(x, dict) else (x.index[0], len(x)))
