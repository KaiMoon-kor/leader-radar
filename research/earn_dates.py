"""미국 실적 발표 시각 (SEC 8-K 항목 2.02, 접수 시각) 수집. python research/earn_dates.py -> data/bt/earn_dates.pkl {종목: DatetimeIndex(UTC)}
초당 6회 이하. 이어받기 가능."""
import json
import pickle
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

import bt3

F = Path("data/bt/earn_dates.pkl")
H = {"User-Agent": "Mozilla/5.0 (research script)", "Accept-Encoding": "gzip, deflate"}
_l, _t = threading.Lock(), [0.0]


def get(u):
    for k in range(3):
        with _l:
            w = _t[0] + 1 / 6 - time.time()
            if w > 0:
                time.sleep(w)
            _t[0] = time.time()
        try:
            r = requests.get(u, headers=H, timeout=40)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
            time.sleep(5 * (k + 1))
        except Exception:
            time.sleep(3)
    return None


def one(a):
    s, cik = a
    j = get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    if not j:
        return s, None
    parts = [j["filings"]["recent"]] + [x for x in (get("https://data.sec.gov/submissions/" + f["name"]) for f in j["filings"]["files"] if f["filingTo"] >= "2004-08-01") if x]
    t = [p["acceptanceDateTime"][i] for p in parts for i in range(len(p["form"])) if p["form"][i] == "8-K" and "2.02" in (p["items"][i] or "")]
    return s, pd.DatetimeIndex(sorted(pd.to_datetime(t, utc=True)))


def main():
    D = pickle.load(open(bt3.OUT / "pre_leader_US.pkl", "rb"))
    syms = [c for c in D["U"].columns if D["U"][c].any()]
    ck = {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in json.loads(Path("data/bt/sec_tickers.json").read_text(encoding="utf-8")).values()}
    out = pickle.loads(F.read_bytes()) if F.exists() else {}
    todo = [(s, ck[s]) for s in syms if s in ck and s not in out]
    print("종목", len(syms), "CIK 있음", sum(s in ck for s in syms), "받을 것", len(todo), flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        for n, (s, v) in enumerate(ex.map(one, todo), 1):
            if v is not None:
                out[s] = v
            if n % 300 == 0:
                F.write_bytes(pickle.dumps(out))
                print(n, f"{time.time() - t0:.0f}s", flush=True)
    F.write_bytes(pickle.dumps(out))
    print("끝", len(out), "종목, 발표", sum(map(len, out.values())), flush=True)


if __name__ == "__main__":
    main()
