"""미장 실적 점수 과거 재현 (SEC EDGAR XBRL, 공시일 기준 = 그 시점에 알 수 있던 실적만).

narrative.earnings_score 와 같은 식: 영업이익 YoY(없으면 EPS) 10 + 매출 YoY 5 + EPS 추정치 변화 10(과거 없음 -> 기본 4).
분기값: 3개월 기간 값, 4분기는 연간 - 1~3분기. 2010년 이후만 신뢰.
"""
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from bt_analyze import OUT
from bt_data import BT

H = {"User-Agent": "leader-radar-backtest research", "Accept-Encoding": "gzip"}
CONCEPTS = {"rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                    "RevenueFromContractWithCustomerIncludingAssessedTax"],
            "op": ["OperatingIncomeLoss"], "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"]}


def cik_map():
    p = BT / "sec_tickers.json"
    if not p.exists():
        r = requests.get("https://www.sec.gov/files/company_tickers.json",
                         headers={"User-Agent": "LeaderRadar Research admin@example.org"}, timeout=30)
        p.write_text(r.text, encoding="utf-8")
    d = json.loads(p.read_text(encoding="utf-8"))
    return {v["ticker"].replace(".", "-"): int(v["cik_str"]) for v in d.values()}


def quarters(units):
    """XBRL 값 목록 -> DataFrame[end, val, filed] (3개월 분기, 4분기 유도)."""
    rows = []
    for u in units:
        if "start" not in u:
            continue
        s, e = pd.Timestamp(u["start"]), pd.Timestamp(u["end"])
        rows.append((s, e, (e - s).days, u["val"], pd.Timestamp(u["filed"])))
    if not rows:
        return pd.DataFrame(columns=["end", "val", "filed"])
    df = pd.DataFrame(rows, columns=["start", "end", "days", "val", "filed"])
    df = df.sort_values("filed").drop_duplicates(["start", "end"], keep="first")   # 최초 공시값 (사후 수정 제외)
    q = df[df["days"].between(80, 100)][["end", "val", "filed"]]
    out = [q]
    for _, a in df[df["days"].between(350, 380)].iterrows():   # 4분기 = 연간 - 3개 분기
        inside = q[(q["end"] > a["start"]) & (q["end"] < a["end"] - pd.Timedelta(days=20))]
        if len(inside) == 3 and not (q["end"].sub(a["end"]).abs() < pd.Timedelta(days=10)).any():
            out.append(pd.DataFrame([{"end": a["end"], "val": a["val"] - inside["val"].sum(), "filed": a["filed"]}]))
    return pd.concat(out).sort_values("end").drop_duplicates("end").reset_index(drop=True)


def fetch(sym_cik):
    sym, cik = sym_cik
    res = {}
    for key, names in CONCEPTS.items():
        for nm in names:
            for _ in range(3):
                try:
                    r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{nm}.json",
                                     headers=H, timeout=30)
                    break
                except Exception:
                    time.sleep(2)
            else:
                continue
            time.sleep(0.15)
            if r.status_code != 200:
                continue
            units = r.json()["units"]
            u = units.get("USD") or units.get("USD/shares") or next(iter(units.values()))
            q = quarters(u)
            if len(q) >= 5:
                # 여러 이름이 있으면 기간이 겹치지 않게 이어붙임 (매출 태그가 2018년 바뀜)
                res[key] = q if key not in res else pd.concat([res[key], q[~q["end"].isin(res[key]["end"])]]) \
                    .sort_values("end").reset_index(drop=True)
    return sym, res


def growth(cur, prev):
    if np.isnan(cur) or np.isnan(prev):
        return np.nan
    if prev <= 0:
        return 9.99 if cur > 0 else np.nan
    return cur / prev - 1


def yoy_at(q, day):
    """day 에 공개돼 있던 최신 분기의 전년 동기 대비."""
    if q is None:
        return np.nan
    k = q[q["filed"] <= day]
    if k.empty:
        return np.nan
    last = k.iloc[-1]
    if (day - last["end"]).days > 200:      # 너무 오래된 실적
        return np.nan
    prev = k[(k["end"] - (last["end"] - pd.DateOffset(years=1))).abs() <= pd.Timedelta(days=20)]
    return growth(float(last["val"]), float(prev.iloc[-1]["val"])) if len(prev) else np.nan


def main():
    import narrative as N
    tr = pd.concat([pd.read_pickle(OUT / "bt_conf_US.pkl")])
    p = BT / "sec_fin.pkl"
    fin = pickle.loads(p.read_bytes()) if p.exists() else {}
    cm = cik_map()
    todo = [(s, cm[s]) for s in tr["sym"].unique() if s in cm and s not in fin]
    print("종목", tr["sym"].nunique(), "CIK 있음", sum(s in cm for s in tr["sym"].unique()), "받을 것", len(todo), flush=True)
    with ThreadPoolExecutor(3) as ex:
        for k, (s, res) in enumerate(ex.map(fetch, todo)):
            fin[s] = res
            if k % 100 == 0:
                print(k, flush=True)
                p.write_bytes(pickle.dumps(fin))
    p.write_bytes(pickle.dumps(fin))
    sd = pd.to_datetime(tr["sig_date"])
    tr["op_yoy"] = [yoy_at(fin.get(s, {}).get("op"), d) for s, d in zip(tr["sym"], sd)]
    tr["eps_yoy"] = [yoy_at(fin.get(s, {}).get("eps"), d) for s, d in zip(tr["sym"], sd)]
    tr["rev_yoy"] = [yoy_at(fin.get(s, {}).get("rev"), d) for s, d in zip(tr["sym"], sd)]
    tr["sc_earn"] = [N.earnings_score({"op_yoy": o, "eps_yoy": e, "rev_yoy": r}, "US")[0] * 30 / 25
                     for o, e, r in zip(tr["op_yoy"], tr["eps_yoy"], tr["rev_yoy"])]
    tr["has_earn"] = tr[["op_yoy", "eps_yoy", "rev_yoy"]].notna().any(axis=1)
    tr.to_pickle(OUT / "bt_earn_US.pkl")
    print("실적 있음", tr["has_earn"].mean().round(2), "2010~ 실적 있음",
          tr.loc[sd >= "2010", "has_earn"].mean().round(2))


if __name__ == "__main__":
    main()
