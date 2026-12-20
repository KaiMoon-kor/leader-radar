"""재현 검증용 시세 (현재 상장 전 종목, 2023-01~). data/bt/replay_{us,kr}.pkl 캐시."""
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import data as D
from bt_data import BT

START = "2023-01-01"


def us():
    p = BT / "replay_us.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    import yfinance as yf
    syms = D.us_listing()["Symbol"].tolist()
    out = {}
    for i in range(0, len(syms), 200):
        d = yf.download(syms[i:i + 200], start=START, auto_adjust=True, progress=False, group_by="ticker", threads=True)
        for s in syms[i:i + 200]:
            try:
                x = d[s][["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(x) > 260:
                    out[s] = x.astype("float32")
            except Exception:
                pass
        print("US", i, len(out), flush=True)
    p.write_bytes(pickle.dumps(out))
    return out


def kr():
    p = BT / "replay_kr.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    import FinanceDataReader as fdr
    import config as C
    lst = D.kr_listing()
    codes = lst[lst["Marcap"] >= C.KR_MIN_MCAP]["Code"].tolist()

    def one(c):
        try:
            x = fdr.DataReader(c, START)[["Open", "High", "Low", "Close", "Volume"]].dropna()
            return c, x.astype("float32") if len(x) > 260 else None
        except Exception:
            return c, None
    with ThreadPoolExecutor(8) as ex:
        out = {c: x for c, x in ex.map(one, codes) if x is not None}
    print("KR", len(out))
    p.write_bytes(pickle.dumps(out))
    return out


def index():
    p = BT / "replay_idx.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    import yfinance as yf
    import FinanceDataReader as fdr
    d = yf.download(["SPY", "QQQ", "IWM"], start=START, auto_adjust=True, progress=False, group_by="ticker")
    out = {"US": {s: d[s].dropna() for s in ["SPY", "QQQ", "IWM"]},
           "KR": {"KOSPI": fdr.DataReader("KS11", START), "KOSDAQ": fdr.DataReader("KQ11", START)}}
    p.write_bytes(pickle.dumps(out))
    return out


if __name__ == "__main__":
    for f in (index, kr, us):
        f()
