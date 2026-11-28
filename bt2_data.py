"""재검증용 넓은 유니버스 (생존편향 축소): 현재 상장 전 종목, 2004~ (yfinance 수정주가).

기존 bt_data 는 '현재 S&P500 구성종목' / '현재 시총 3천억 이상' 이라 오른 종목만 골라 담는 선택 편향이 컸다.
여기서는 현재 상장 전 종목을 받고, 거래대금 필터는 신호 시점 값으로 적용한다 (상장폐지 종목은 여전히 없음).
"""
import pickle

import data as D
from bt_data import BT, _dl

START = "2004-01-01"


def _load(name, fn):
    p = BT / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    obj = fn()
    p.write_bytes(pickle.dumps(obj))
    return obj


def us_all():
    return _load("all_us", lambda: _dl(D.us_listing()["Symbol"].tolist(), start=START))


def kr_all():
    def fn():
        lst = D.kr_listing()
        syms = [c + (".KS" if m == "KOSPI" else ".KQ") for c, m in zip(lst["Code"], lst["Market"])]
        return {k.split(".")[0]: v for k, v in _dl(syms, start=START).items()}
    return _load("all_kr", fn)


if __name__ == "__main__":
    print("KR", len(kr_all()), flush=True)
    print("US", len(us_all()), flush=True)
