"""과거 시가총액 상위 종목 (bull_rules.py 용). python research/topcap_data.py US | KR | check   -> data/bt/topcap_US.pkl, topcap_KR.pkl

미국: 해마다 거래대금 상위 50 종목의 합집합 + BRK-B. 시총 = 야후 분할만 반영한 종가 × SEC 희석 가중평균 주식수(그 뒤 분할 반영).
      주식수는 2007 회계연도부터 있어 그 전은 가장 이른 값으로 채움 -> 위키백과 분기별 세계 시총 표와 대조. 상장폐지 종목 없음 (2005~ 상위 10위 안에는 폐지된 회사가 없음).
한국: 네이버 종가 × 상장주식수. 과거 주식수를 무료로 주는 곳이 없어 야후(2015~)와 지금 상장주식수로 근사 (A). 지금 주식수로 고정한 것(B)도 만들어 결론이 같은지 본다.
      상장폐지 종목 포함(마지막 상장주식수). 코스닥 -> 코스피 이전상장은 큰 회사만 날짜를 적어 넣음.
"""
import json
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import bt3_data as B3
from bt_data import BT

UA = {"User-Agent": "research client"}
FOREIGN = {"BABA", "BIDU", "JD", "PDD", "TSM", "ASML", "NVO", "BP", "VOD", "NOK", "PBR", "VALE", "SAP", "RIO", "BHP", "SHEL", "AZN", "TM", "NIO", "BB", "STX", "ERIC", "ITUB", "SE", "SPOT", "ARM", "SHOP", "TEVA", "HDB", "UBS", "HSBC", "GOOG"}
# 코스닥 -> 코스피 이전상장일 (시총 상위에 들 만한 회사만)
MOVED = {"035420": "2008-11-28", "032640": "2008-04-21", "020560": "2008-03-28", "039490": "2009-08-24", "039130": "2011-11-01", "026960": "2016-07-15", "035720": "2017-07-10",
         "068270": "2018-02-09", "003670": "2019-05-29", "022100": "2024-01-02", "066970": "2024-01-29", "034230": "2024-06-24"}
VISA = {"2008-03-01": 3.0e9, "2012-01-01": 2.7e9, "2015-01-01": 2.45e9, "2018-01-01": 2.3e9, "2021-01-01": 2.18e9, "2024-01-01": 2.03e9, "2026-01-01": 1.93e9}      # A주 환산, 4:1 분할 반영
# 한국 후보: 2005년 이후 한 번이라도 시총 상위 15위 안팎이었던 회사. 감자·대량 증자로 '지금 주식수 × 옛 주가' 가 부풀려지는 회사를 막으려고 직접 적음.
# 순위는 그날의 시총으로 정하므로 목록 자체가 앞날을 보지는 않는다 (빠뜨린 회사가 있으면 그만큼 부정확).
KS_C = """005930 000660 005380 005490 015760 060000 105560 055550 053000 316140 086790 024110 004940 017670 030200 032390 034220 066570 051910 003550 009540 329180 042660 010140 012330 000270 096770 003600
034730 010950 033780 023530 004170 139480 000830 028260 032830 000810 088350 035420 035720 018260 090430 002790 051900 068270 207940 006400 373220 323410 377300 352820 259960 302440 361610 011200 003670 012450
034020 402340 009150 138040 267260 042700 298040 010130 064350 006800 000720 003490 011170 036460 047040 006360 078930 267250 272210 009830 021240 035250 036570 251270 079550 022100 047050 086280 010120 443060 454910 450080""".split()
KQ_C = """035420 032640 020560 033630 026960 028150 035760 028080 034230 035720 041960 072870 044490 046890 089480 014620 023160 039490 053660 068270 036490 003670 022100 095660 130960 056190 053800 091700 096530 041510 112040
121440 078340 039030 030530 240810 086900 084990 016170 215600 263750 253450 028300 151910 036490 032500 145020 247540 086520 068760 091990 196170 095700 293490 278280 066970 403870 141080 277810 035900 214150 000250 950160
298380 087010 214450 058470 310210 108490 226950 347850 036830 005290 237690 214370 048410 299660 067630 115450 085660 257720 039200 357780 046440 067160 140410 319660 376300 445680""".split()
# 야후 자료(2015~) 전의 상장주식수 (백만 주, 지금 분할 기준). 증자가 컸던 회사만
OLD = {"000660": {"2003": 440, "2008": 459, "2009": 589, "2012": 694}, "055550": {"2003": 300, "2006": 360, "2007": 396, "2009": 474}, "034220": {"2003": 325, "2005-08": 358}, "086790": {"2003": 200, "2006": 212, "2011": 243, "2013": 290},
       "024110": {"2003": 380, "2009": 456, "2011": 545}, "053000": {"2003": 806}, "034020": {"2003": 104}, "105560": {"2008": 356, "2009-09": 386}, "009540": {"2003": 76}, "010140": {"2003": 231}, "030200": {"2003": 284, "2007": 273, "2009-07": 261}, "035720": {"2003": 61, "2010": 67}, "068270": {"2003": 150, "2009": 230},
       # 감자 때문에 네이버 옛 주가가 부풀려진 회사: 당시 실제 시총에 맞춘 환산 주식수
       "042660": {"2003": 43}, "011200": {"2003": 22}, "053660": {"2003": 5.3}, "048410": {"2003": 0.3}, "035900": {"2003": 0.3}}
BRK = {"2004-01-01": 2.306e9, "2010-03-01": 2.47e9, "2019-01-01": 2.45e9, "2020-12-31": 2.33e9, "2022-01-01": 2.21e9, "2024-01-01": 2.16e9}     # 연차보고서 A주 환산 × 1500


def _shares(a):
    sym, cik = a
    best = {}
    for tag in ("WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"):
        for k in range(3):
            try:
                r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json", headers=UA, timeout=30)
                break
            except requests.RequestException:
                time.sleep(1 + k)
        else:
            continue
        time.sleep(.25)
        if r.status_code != 200:
            continue
        for x in r.json()["units"].get("shares", []):
            if x["val"] > 1e6 and (x["end"] not in best or x["filed"] < best[x["end"]][1]):
                best[x["end"]] = (x["val"], x["filed"])
        if best:
            break
    return sym, best


def us():
    import yfinance as yf
    px = B3.us_full()
    dv = pd.DataFrame({s: (d["Close"] * d["Volume"]).loc["2004":].resample("YE").mean() for s, d in px.items() if len(d) > 60})
    names = sorted(({s for _, r in dv.iterrows() for s in r.nlargest(50).index} | {"UNH", "MA", "ABBV", "PEP", "PM", "KO", "ORCL", "HD", "COST", "VZ", "LLY", "MRK", "ABT", "DIS", "MCD"}) - FOREIGN)
    m = json.load(open(BT / "sec_tickers.json"))
    cik = {v["ticker"]: v["cik_str"] for v in (m.values() if isinstance(m, dict) else m)}
    t = [(s, cik[s]) for s in names if s in cik]
    with ThreadPoolExecutor(3) as ex:
        sh = dict(ex.map(_shares, t))
    sh = {s: v for s, v in sh.items() if v and s != "V"}
    raw = yf.download(sorted(sh) + ["BRK-B", "V"], start="2003-06-01", auto_adjust=False, actions=True, progress=False, group_by="ticker")
    cap, tr = {}, {}
    for s in sorted(sh) + ["BRK-B", "V"]:
        d = raw[s].dropna(subset=["Close"])
        if len(d) < 60:
            continue
        sp = d["Stock Splits"]
        sp = sp[sp > 0]
        if s in ("BRK-B", "V"):
            v = pd.Series(BRK if s == "BRK-B" else VISA)
        else:
            v = pd.Series({e: q * float(np.prod(sp[sp.index > f])) for e, (q, f) in sh[s].items()})
        v.index = pd.to_datetime(v.index)
        v = v.sort_index()
        med = v.rolling(5, center=True, min_periods=1).median()          # 단위를 잘못 적은 보고 제거
        v = v[(v / med).between(.5, 2)]
        cap[s] = d["Close"] * v.reindex(d.index.union(v.index)).ffill().bfill().reindex(d.index)
        tr[s] = d["Adj Close"]
    out = {"cap": pd.DataFrame(cap), "tr": pd.DataFrame(tr)}
    pickle.dump(out, open(BT / "topcap_US.pkl", "wb"))
    print("미국 후보", len(names), "주식수 있음", len(cap), "빠진 종목", sorted(set(names) - set(cap))[:60])


def kr():
    import FinanceDataReader as fdr
    import yfinance as yf
    px, meta = B3.kr_full(), B3.kr_meta()
    lst = pd.read_pickle(sorted((BT.parent / "cache").glob("kr_listing_*.pkl"))[-1]).set_index("Code")["Stocks"].astype(float)
    dl = fdr.StockListing("KRX-DELISTING")
    dl = dl[dl["SecuGroup"] == "주권"].sort_values("DelistingDate").drop_duplicates("Symbol", keep="last").set_index("Symbol")["ListingShares"].astype(float)
    ok = [c for c in px if c in meta.index and not meta.at[c, "pref"] and not meta.at[c, "spac"]]
    now = pd.Series({c: lst.get(c, np.nan) if pd.isna(meta.at[c, "delisted"]) else dl.get(c, np.nan) for c in ok}).dropna()
    C = pd.DataFrame({c: px[c]["Close"] for c in now.index}).astype(float).loc["2003-06":]
    B = C * now
    kq = meta["market"].eq("KOSDAQ")
    cand = {c for c in KS_C + KQ_C if c in B}
    print("시세 없는 후보", [c for c in KS_C + KQ_C if c not in B])

    def y(c):
        if pd.notna(meta.at[c, "delisted"]):
            return c, None, None
        try:
            t = yf.Ticker(f"{c}.{'KQ' if kq[c] else 'KS'}")
            s = t.get_shares_full(start="2004-01-01")
            sp = t.splits
            return c, None if s is None else pd.Series(s.values, pd.to_datetime(s.index).tz_localize(None)), pd.Series(sp.values, pd.to_datetime(sp.index).tz_localize(None))
        except Exception:
            return c, None, None
    with ThreadPoolExecutor(6) as ex:
        ys = list(ex.map(y, sorted(cand)))
    A, chg = B[sorted(cand)].copy(), {}
    for c, s, sp in ys:
        if s is None or len(s) < 8:
            continue
        s = s[s > 0].groupby(level=0).last().astype(float)
        s = s.resample("QE").median().ffill()
        for i in range(len(s) - 1, 0, -1):                                # 분할·병합: 주식수가 정수배로 뛰었는데 (분할 반영) 종가는 끊기지 않음
            f = s.iloc[i] / s.iloc[i - 1]
            hit = [k for k in (2, 2.5, 4, 5, 10, 20, 50, .5, .2, .1) if abs(f / k - 1) < .06]
            w = C[c].loc[s.index[i - 1] - pd.Timedelta(days=100):s.index[i]].dropna().pct_change()
            if hit and w.abs().max() < .301:
                s.iloc[:i] *= hit[0]
        r = (s / s.iloc[-1]).clip(.1, 3)
        chg[c] = round(float(r.iloc[0]), 2)
        A[c] = C[c] * now[c] * r.reindex(C.index, method="ffill").fillna(r.iloc[0]).values
    for c, v in OLD.items():
        v = pd.Series(v, dtype=float)
        v.index = pd.to_datetime([d if "-" in d else d + "-01" for d in v.index], format="%Y-%m")
        x = v.reindex(C.index.union(v.index)).ffill().reindex(C.index).loc[:"2014"] * 1e6
        A.loc[x.index, c] = C[c].loc[x.index] * x
    pickle.dump({"capA": A, "capB": B[sorted(cand)], "close": C[sorted(cand)], "kosdaq": {c: bool(kq[c]) for c in cand}, "moved": MOVED}, open(BT / "topcap_KR.pkl", "wb"))
    nm = meta["name"]
    print("한국 후보", len(cand), "야후 주식수", len(chg), "| 2015년 주식수가 지금과 25% 넘게 다른 종목", {nm[c]: x for c, x in chg.items() if abs(x - 1) > .25})


def members(m, day, n=10, var="A"):
    """day 이전 마지막 종가 기준 상위 n. m: US / KS / KQ"""
    d = _load(m, var)
    i = d.index.searchsorted(pd.Timestamp(day)) - 1
    r = d.iloc[i].copy()
    if m != "US":
        k = _load.meta
        for c in r.index:
            if c not in (KQ_C if m == "KQ" else KS_C):
                r[c] = np.nan
                continue
            on_kq = k["kosdaq"][c] or (c in MOVED and pd.Timestamp(day) < pd.Timestamp(MOVED[c]))
            if on_kq != (m == "KQ"):
                r[c] = np.nan
    return r.nlargest(n)


_c = {}


def _load(m, var="A"):
    if (m, var) not in _c:
        x = pickle.load(open(BT / f"topcap_{'US' if m == 'US' else 'KR'}.pkl", "rb"))
        _load.meta = x if m != "US" else getattr(_load, "meta", None)
        _c[(m, var)] = (x["cap"] if m == "US" else x["cap" + var]).ffill(limit=10)
    return _c[(m, var)]


def check():
    import io
    r = requests.get("https://en.wikipedia.org/w/api.php?action=parse&page=List_of_public_corporations_by_market_capitalization&prop=text&format=json", headers={"User-Agent": "research client"}, timeout=40).json()
    tb = pd.read_html(io.StringIO(r["parse"]["text"]["*"]))
    al = {"General Electric": "GE", "ExxonMobil": "XOM", "Exxon Mobil": "XOM", "Microsoft": "MSFT", "Citigroup": "C", "Walmart": "WMT", "Wal-Mart": "WMT", "Johnson & Johnson": "JNJ", "Pfizer": "PFE", "Bank of America": "BAC", "Apple Inc.": "AAPL", "Apple": "AAPL",
          "Procter & Gamble": "PG", "AT&T": "T", "Berkshire Hathaway": "BRK-B", "Google": "GOOGL", "Alphabet Inc.": "GOOGL", "Alphabet": "GOOGL", "Amazon": "AMZN", "Amazon.com": "AMZN", "Facebook": "META", "Meta": "META", "Meta Platforms": "META", "JPMorgan Chase": "JPM", "Wells Fargo": "WFC",
          "Chevron": "CVX", "IBM": "IBM", "Intel": "INTC", "Nvidia": "NVDA", "Tesla": "TSLA", "Visa": "V", "UnitedHealth": "UNH", "UnitedHealth Group": "UNH", "Eli Lilly": "LLY", "Broadcom": "AVGO", "AIG": "AIG", "American International Group": "AIG", "Altria": "MO", "Cisco": "CSCO"}
    import re
    rows, unk = [], set()
    yr = 2026
    for t in tb[1:22]:
        for qn in range(1, 5):
            c = [x for x in t.columns if str(x).startswith(("First", "Second", "Third", "Fourth")[qn - 1] + " quarter")]
            for v in (t[c[0]] if c else []), (t[c[1]] if len(c) > 1 else []):
                for z in v:
                    g = re.match(r"^\W*([A-Za-z&.\- ]+?)[\s\W]*([\d,]{1,}(?:\.\d+)?)\s*(?:\[\w+\]\s*)*$", str(z))
                    if g:
                        n = g.group(1).strip()
                        (rows.append((yr, qn, al[n], float(g.group(2).replace(",", "")))) if n in al else unk.add(n))
        yr -= 1
    w = pd.DataFrame(rows, columns=["y", "q", "s", "wiki"]).drop_duplicates(["y", "q", "s"])
    cap = _load("US")
    w["our"] = [cap[s].loc[:f"{y}-{q * 3:02d}"].iloc[-1] / 1e9 if s in cap else np.nan for y, q, s in zip(w.y, w.q, w.s)]
    w["our"] /= np.where(w.our / w.wiki > 30, 1e3, 1)               # 표마다 단위가 다름 (조 / 십억 달러)
    w["r"] = w.our / w.wiki
    print("위키 대조", len(w), "건, 비율 중앙값", round(w.r.median(), 3), "10% 넘게 다른 비율", round(((w.r - 1).abs() > .1).mean(), 3), "| 이름 못 찾음", sorted(unk)[:25])
    print(w[(w.r - 1).abs() > .15].to_string(max_rows=40))
    g = w.groupby(["y", "q"])
    miss = {f"{y}Q{q}": sorted(set(x.s) - set(members("US", pd.Timestamp(y, q * 3, 28) + pd.Timedelta(days=5)).index)) for (y, q), x in g}
    print("위키 상위 10(미국 회사)인데 우리 상위 10에 없음:", {k: v for k, v in miss.items() if v})
    nm = B3.kr_meta()["name"]
    for y in range(2006, 2027, 2):
        print(y, "US", list(members("US", f"{y}-01-01").index), "\n     KS", [nm[c] for c in members("KS", f"{y}-01-01").index], "\n     KQ", [nm[c] for c in members("KQ", f"{y}-01-01").index])
    same = [len(set(members(m, d).index) & set(members(m, d, var="B").index)) for m in ("KS", "KQ") for d in pd.date_range("2005-07-01", "2026-10-01", freq="QS")]
    print("한국 주식수 가정 A, B 의 상위 10 겹침 평균", np.mean(same))


if __name__ == "__main__":
    {"US": us, "KR": kr, "check": check}[sys.argv[1]]()
