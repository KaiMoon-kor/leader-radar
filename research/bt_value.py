"""적정주가 백테스트 (미국 S&P500, 2010~).

기존 백테스트 거래(trades_US.pkl, 진입 A, 50일선 청산 X2)에 진입 시점의 적정주가 판정을 붙여
저평가/적정/고평가 그룹별 성과를 비교한다.

재무: SEC XBRL (companyconcept) - 공시일(filed) 기준으로만 사용해 미래 정보 누수 방지.
  EPS(희석) 분기값, 자본총계, 발행주식수. 4분기 = 연간 - 1~3분기.
주가: yfinance 액면분할 조정 종가. 공시 EPS는 공시 이후 분할만큼 나눠 같은 기준으로 맞춘다.

변형
  PEER_TTM : 같은 GICS 섹터 S&P500 종목의 TTM PER 중앙값 × 자기 TTM EPS          (현실적)
  PEER_FWD : 같은 섹터의 '실제 다음 4분기 EPS' 기준 PER 중앙값 × 자기 다음 4분기 EPS (선견 편향; 컨센서스가 완벽할 때의 상한)
  OWN_TTM  : 자기 과거 3년 TTM PER 중앙값 × TTM EPS                                  (한국 실전 방식과 동일)
경기순환·금융 섹터(Energy, Materials, Financials)는 PBR × BPS.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from bt_analyze import OUT, load as load_trades
from bt_data import BT

SEC = BT / "sec"
SEC.mkdir(exist_ok=True)
UA = {"User-Agent": "leader-radar research bot research@example.com"}
CYC = {"Energy", "Materials", "Financials"}
CLIP = {"PER": (5, 50), "PBR": (0.3, 10)}


# ---------------- 데이터 ----------------
def cik_map():
    p = SEC / "tickers.json"
    if not p.exists():
        p.write_text(requests.get("https://www.sec.gov/files/company_tickers.json", headers=UA, timeout=30).text, encoding="utf-8")
    j = json.loads(p.read_text(encoding="utf-8"))
    return {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in j.values()}


def concept(sym, cik, tax, name):
    p = SEC / f"{sym}_{name}.json"
    if p.exists():
        t = p.read_text(encoding="utf-8")
        return json.loads(t) if t else None
    time.sleep(0.12)
    r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/{tax}/{name}.json", headers=UA, timeout=30)
    p.write_text(r.text if r.ok else "", encoding="utf-8")
    return r.json() if r.ok else None


def facts(sym, cik):
    def first(*cands):
        for tax, nm in cands:
            j = concept(sym, cik, tax, nm)
            if j:
                return j
        return None
    eps = first(("us-gaap", "EarningsPerShareDiluted"), ("us-gaap", "EarningsPerShareBasic"))
    eq = first(("us-gaap", "StockholdersEquity"),
               ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"))
    sh = first(("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding"))
    return eps, eq, sh


def _rows(j, unit):
    if not j:
        return pd.DataFrame()
    u = j.get("units", {}).get(unit)
    if not u:
        return pd.DataFrame()
    d = pd.DataFrame(u)
    for c in ("start", "end", "filed"):
        if c in d:
            d[c] = pd.to_datetime(d[c])
    return d


def quarterly_eps(j):
    """분기 EPS (기간 종료일, 최초 공시일, 값). 4분기는 연간 - 3개 분기."""
    d = _rows(j, "USD/shares")
    if d.empty or "start" not in d:
        return pd.DataFrame()
    d = d.sort_values("filed").drop_duplicates(["start", "end"], keep="first")
    d["days"] = (d["end"] - d["start"]).dt.days
    q = d[d["days"].between(80, 100)][["start", "end", "filed", "val"]]
    a = d[d["days"].between(350, 380)]
    extra = []
    for _, r in a.iterrows():
        inside = q[(q["start"] >= r["start"] - pd.Timedelta(days=5)) & (q["end"] <= r["end"] - pd.Timedelta(days=20))]
        if len(inside) == 3 and not (q["end"].sub(r["end"]).abs() < pd.Timedelta(days=10)).any():
            extra.append({"start": inside["end"].max(), "end": r["end"], "filed": r["filed"],
                          "val": r["val"] - inside["val"].sum()})
    q = pd.concat([q, pd.DataFrame(extra)], ignore_index=True)
    return q.sort_values("end").drop_duplicates("end", keep="first").reset_index(drop=True)


def instants(j, unit):
    d = _rows(j, unit)
    if d.empty:
        return pd.DataFrame()
    # 주식 종류가 여러 개면 같은 공시(accn)·같은 날짜 값을 합산
    d = d.groupby(["accn", "end"], as_index=False).agg(val=("val", "sum"), filed=("filed", "min"))
    return d.sort_values("filed").drop_duplicates("end", keep="first").sort_values("end").reset_index(drop=True)


def split_factor(splits, after):
    """after 이후 분할 비율 곱."""
    s = splits[splits.index > after]
    return float(s.prod()) if len(s) else 1.0


# ---------------- 시점별 지표 ----------------
def panel(sym, cik, close, splits, dates):
    eps_j, eq_j, sh_j = facts(sym, cik)
    q = quarterly_eps(eps_j)
    eq = instants(eq_j, "USD")
    sh = instants(sh_j, "shares")
    out = {}
    if q.empty:
        return out
    # 공시 이후 분할만큼 나눠 오늘 기준으로
    q["adj"] = [v / split_factor(splits, f) for v, f in zip(q["val"], q["filed"])]
    if not sh.empty:
        sh["adj"] = [v * split_factor(splits, f) for v, f in zip(sh["val"], sh["filed"])]
    for d in dates:
        if d not in close.index:
            continue
        px = float(close.loc[d])
        known = q[q["filed"] <= d]
        rec = {}
        if len(known) >= 4:
            last4 = known.iloc[-4:]
            if (last4["end"].iloc[-1] - last4["end"].iloc[0]).days < 300:
                rec["ttm"] = float(last4["adj"].sum())
        fut = q[q["end"] > d].iloc[:4]
        if len(fut) == 4 and (fut["end"].iloc[0] - d).days < 120:
            rec["ntm"] = float(fut["adj"].sum())
        if not eq.empty and not sh.empty:
            e = eq[eq["filed"] <= d]
            s = sh[sh["filed"] <= d]
            if len(e) and len(s) and s["adj"].iloc[-1] > 0:
                rec["bps"] = float(e["val"].iloc[-1] / s["adj"].iloc[-1])
        rec["px"] = px
        for k, nm in (("ttm", "pe"), ("ntm", "pe_f"), ("bps", "pb")):
            v = rec.get(k)
            rec[nm] = px / v if v and v > 0 else np.nan
        out[d] = rec
    return out


def main():
    import yfinance as yf
    import FinanceDataReader as fdr

    t = load_trades()
    t = t[(t["market"] == "US") & (t["method"] == "A")].copy()
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    t = t[(t["entry_date"] >= "2010-07-01") & (t["rs"] >= 80)].copy()
    # 실전 규칙 표본(엄격) + 전체 신호 표본(넓음, 통계력 확보용)
    t["strict"] = (t["grade"] != "C") & (t["rr"] >= 3) & (t["dist"] >= -0.03)
    print("거래: 전체", len(t), "엄격", int(t["strict"].sum()), flush=True)

    sp = fdr.StockListing("S&P500")
    sector = {s.replace(".", "-"): sec for s, sec in zip(sp["Symbol"], sp["Sector"])}
    syms = sorted(sector)
    ciks = cik_map()

    px_p = BT / "val_prices.pkl"
    if px_p.exists():
        raw = pd.read_pickle(px_p)
    else:
        raw = yf.download(syms, start="2007-01-01", auto_adjust=False, actions=True, progress=False,
                          group_by="ticker", threads=True)
        raw.to_pickle(px_p)

    # 월말 패널 (동종 중앙값·자기 과거 중앙값용) + 거래 진입일
    month_ends = pd.date_range("2008-01-31", t["entry_date"].max(), freq="BME")
    need = t.groupby("sym")["entry_date"].apply(list).to_dict()
    pan_p = BT / "val_panel.pkl"
    if pan_p.exists():
        pan = pd.read_pickle(pan_p)
    else:
        recs = []
        for i, s in enumerate(syms):
            if s not in ciks:
                continue
            try:
                c = raw[s]["Close"].dropna()
                spl = raw[s]["Stock Splits"].fillna(0)
                spl = spl[spl > 0]
            except Exception:
                continue
            idx = c.index
            ds = set(idx[idx.searchsorted(month_ends[month_ends <= idx[-1]]).clip(0, len(idx) - 1)])
            ds |= {idx[min(idx.searchsorted(d), len(idx) - 1)] for d in need.get(s, [])}
            for d, r in panel(s, ciks[s], c, spl, sorted(ds)).items():
                recs.append({"sym": s, "date": d, **r})
            if i % 50 == 0:
                print(i, s, len(recs), flush=True)
        pan = pd.DataFrame(recs)
        pan.to_pickle(pan_p)
    pan["sector"] = pan["sym"].map(sector)
    pan["month"] = pan["date"].dt.to_period("M")
    print("패널:", len(pan), "행,", pan["sym"].nunique(), "종목")

    # 섹터·월별 중앙값 (양수, 클립)
    def med(x, lo, hi):
        x = x[(x > 0) & np.isfinite(x)]
        return float(np.clip(x.median(), lo, hi)) if len(x) >= 5 else np.nan
    sec_m = pan.groupby(["sector", "month"]).agg(
        pe=("pe", lambda x: med(x, *CLIP["PER"])), pe_f=("pe_f", lambda x: med(x, *CLIP["PER"])),
        pb=("pb", lambda x: med(x, *CLIP["PBR"])))

    rows = []
    for _, tr in t.iterrows():
        s, d = tr["sym"], tr["entry_date"]
        me = pan[(pan["sym"] == s) & (pan["date"] >= d - pd.Timedelta(days=4))].head(1)
        if me.empty:
            continue
        me = me.iloc[0]
        sec = sector.get(s)
        prev_m = (d.to_period("M") - 1)
        try:
            sm = sec_m.loc[(sec, prev_m)]
        except KeyError:
            continue
        hist = pan[(pan["sym"] == s) & (pan["date"] < d) & (pan["date"] >= d - pd.Timedelta(days=3 * 365))]["pe"]
        own = med(hist, *CLIP["PER"]) if len(hist) >= 12 else np.nan
        r = {"sym": s, "entry_date": d, "sector": sec, "R": tr["R_X2"], "regime": tr["regime"], "strict": tr["strict"],
             "pe": me["pe"], "pe_f": me["pe_f"], "pb": me["pb"]}
        cyc = sec in CYC

        def up(own_mult, my_mult):
            if not np.isfinite(own_mult) or not np.isfinite(my_mult) or my_mult <= 0:
                return np.nan
            return own_mult / my_mult - 1      # 적정 멀티플 / 현재 멀티플 - 1 = 적정가 / 현재가 - 1
        if cyc:
            u = up(sm["pb"], me["pb"])
            r.update(PEER_TTM=u, PEER_FWD=u, OWN_TTM=np.nan, method="PBR")
        else:
            def ok(pe):
                return np.isfinite(pe) and 0 < pe <= 100
            r.update(PEER_TTM=up(sm["pe"], me["pe"]) if ok(me["pe"]) else np.nan,
                     PEER_FWD=up(sm["pe_f"], me["pe_f"]) if ok(me["pe_f"]) else np.nan,
                     OWN_TTM=up(own, me["pe"]) if ok(me["pe"]) else np.nan, method="PER")
        rows.append(r)
    v = pd.DataFrame(rows)
    v.to_csv(OUT / "value_trades_US.csv", index=False, encoding="utf-8-sig")
    print("판정 붙은 거래:", len(v))

    def lab(u):
        return np.where(u >= 0.2, "저평가", np.where(u <= -0.2, "고평가", "적정"))

    def st(r):
        r = r.dropna()
        if len(r) == 0:
            return {"n": 0}
        pos, neg = r[r > 0].sum(), -r[r < 0].sum()
        return {"n": len(r), "avgR": r.mean(), "win": (r > 0).mean(), "PF": pos / neg if neg else np.nan}

    out = []
    for var in ["PEER_TTM", "PEER_FWD", "OWN_TTM"]:
        x = v[v[var].notna()].copy()
        x["lab"] = lab(x[var])
        x["q"] = pd.qcut(x[var], 5, labels=["Q1 가장 비쌈", "Q2", "Q3", "Q4", "Q5 가장 쌈"])
        for period, m in [("넓음 2010~2017", x["entry_date"] < "2018-01-01"), ("넓음 2018~", x["entry_date"] >= "2018-01-01"),
                          ("넓음 전체", x["entry_date"].notna()), ("엄격(실전 규칙)", x["strict"]),
                          ("엄격·지수200선위", x["strict"] & (x["regime"] == 1))]:
            for g in ["저평가", "적정", "고평가"]:
                out.append({"variant": var, "period": period, "group": g, **st(x[m & (x["lab"] == g)]["R"])})
        for qq in x["q"].cat.categories:
            out.append({"variant": var, "period": "전체(5분위)", "group": qq, **st(x[x["q"] == qq]["R"])})
    nan_all = v[v["PEER_TTM"].isna()]
    out.append({"variant": "PEER_TTM", "period": "전체", "group": "판정 불가(적자·PER100+)", **st(nan_all["R"])})
    o = pd.DataFrame(out).dropna(subset=["n"])
    o = o[o["n"] > 0]
    o.to_csv(OUT / "value_compare_US.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(o.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
