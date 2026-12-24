"""내러티브 종목과 레이더 후보가 왜 덜 겹치나. python research/narrative_overlap.py [YYYYMMDD]

1) 공개 사이트의 현재 후보 중 내러티브 배지 비율, 배지 없는 후보의 업종
2) 시세 캐시(YYYYMMDD, 기본 가장 최근)로 유동성 통과 전 종목을 내러티브 소속/나머지로 나눠
   추세 조건 -> RS 80 -> 베이스 있음 -> 연장 아님 -> 등급 C 아님 단계별 통과율 비교
"""
import collections
import pickle
import sys

import numpy as np
import pandas as pd
import requests

import analysis as A
import config as C
import data as D
import story as ST

pd.set_option("display.width", 220)


def now():
    d = requests.get("https://kaimoon-kor.github.io/leader-radar/data/latest.json", timeout=60).json()
    tags = d["narrative"]["tags"]
    LIVE = ("매수 검토", "매수 검토(거래량 확인)", "돌파 대기", "지수 약세 보류", "관찰")
    for m in ("US", "KR"):
        c = [r for r in d["candidates"] if r["market"] == m]
        for nm, x in (("오늘 볼 종목(1·2순위)", [r for r in c if r["action"] in LIVE]),
                      ("자리 아닌 주도주", [r for r in c if r["action"] not in LIVE + ("손익비 부족",)]),
                      ("손익비 부족", [r for r in c if r["action"] == "손익비 부족"])):
            t = [r for r in x if f"{m}:{r['symbol']}" in tags]
            print(m, nm, f"{len(t)}/{len(x)}", collections.Counter(g["id"] for r in t for g in tags[f"{m}:{r['symbol']}"]).most_common())
        no = collections.Counter(r["sector"] for r in c if f"{m}:{r['symbol']}" not in tags)
        print("  배지 없는 후보 업종:", no.most_common(14))
    for s in d["narrative"]["stories"]:
        print(s["id"], s["stage"], {m: [(c["ind"], c["state"], c["r3"]) for c in s[m]["chips"]][:4] for m in ("US", "KR") if m in s})


def funnel(day):
    for m, lst, key, mn in (("US", D.us_listing, "Symbol", C.US_MIN_DOLLAR_VOL), ("KR", D.kr_listing, "Code", C.KR_MIN_VALUE)):
        px = pickle.loads((D.CACHE / f"{m.lower()}_prices_{day}.pkl").read_bytes())
        li = lst().drop_duplicates(key).set_index(key)
        liq = {s: d for s, d in px.items() if len(d) >= 260 and s in li.index and (d["Close"] * d["Volume"]).iloc[-20:].mean() >= mn}
        rs = pd.Series({s: A.rs_raw(d["Close"]) for s, d in liq.items()}).dropna().rank(pct=True) * 100
        cd = pd.DataFrame({"market": m, "symbol": list(rs.index), "name": [str(li.at[s, "Name"]) for s in rs.index],
                           "sector": [li.at[s, "Industry"] for s in rs.index]})
        mem = {s["id"]: set(ST._members(s, cd, m)["symbol"]) for s in ST.STORIES}
        rows = {}
        for s in rs.index:
            d = liq[s]
            b = A.analyze_base(d) if rs[s] >= 80 else None
            tt = bool(A.trend_template(d)["ok"])
            rows[s] = {"rs": rs[s], "r3": d["Close"].iloc[-1] / d["Close"].iloc[-64] - 1, "추세": tt, "RS80": rs[s] >= 80, "추세+RS80": tt and rs[s] >= 80,
                       "등급·위치 통과": bool(tt and b and b["state"] != "연장" and A.grade(b) != "C")}
        t = pd.DataFrame(rows).T.astype(float)
        print(f"\n### {m} (시세 {max(d.index[-1] for d in liq.values()).date()}, 유동성 통과 {len(t)}종목)")
        out = []
        allm = set().union(*mem.values())
        for nm, x in [("전체", t), ("내러티브 소속", t[t.index.isin(allm)]), ("소속 아님", t[~t.index.isin(allm)])] + [(k, t[t.index.isin(v)]) for k, v in mem.items() if v]:
            out.append({"묶음": nm, "종목": len(x), "RS 중앙": round(x["rs"].astype(float).median()), "3개월% 중앙": round(x["r3"].astype(float).median() * 100, 1),
                        **{k: f"{int(x[k].sum())} ({x[k].mean() * 100:.0f}%)" for k in ("추세", "RS80", "추세+RS80", "등급·위치 통과")}})
        print(pd.DataFrame(out).to_string(index=False))
        # 후보가 많이 나오는데 지도에 없는 업종
        t["ind"] = [li.at[s, "Industry"] for s in t.index]
        g = t[~t.index.isin(allm)].groupby("ind")["추세+RS80"].agg(["sum", "size"]).astype(float)
        g["비율%"] = (g["sum"] / g["size"] * 100).round()
        print("지도에 없는데 추세+RS80 이 많은 업종:", g[(g["size"] >= 5)].sort_values("sum", ascending=False).head(10).to_dict("index"))


if __name__ == "__main__":
    now()
    days = sorted(p.stem.split("_")[-1] for p in D.CACHE.glob("us_prices_*.pkl"))
    print("캐시", days)
    funnel(sys.argv[1] if len(sys.argv) > 1 else days[-1])
