"""50일선 청산의 휩쏘 대응 비교.

기존 거래(진입 A)의 진입가·손절가를 그대로 두고 청산 규칙만 바꿔 재계산한다.
  E1 종가 50일선 이탈 -> 다음 날 시가            (현재 규칙, 기존 X2와 동일)
  E2 이틀 연속 종가 50일선 아래 -> 다음 날 시가
  E3 종가가 50일선보다 2% 이상 아래 -> 다음 날 시가
  E4 종가 이탈 다음 날, 이탈일 저가를 깨면 그 가격에 매도 (안 깨면 무효)
  E5 종가 이탈 + 거래량 50일 평균 이상일 때만
  E6 주봉: 주 마지막 거래일 종가가 50일선 아래 -> 다음 날 시가
  E7 절반 매도 (E1) + 나머지 E2
손절가 터치는 모든 규칙에서 즉시 매도. 비용: 미국 0.2%, 한국 0.5%.
휩쏘율: 50일선 사유 청산 후 20거래일 안에 청산가 +5%를 넘긴 비율.
"""
import numpy as np
import pandas as pd

import bt_data as B
from bt_analyze import OUT, load

COST = {"US": 0.002, "KR": 0.005}
MAX_HOLD = 500


def arrays(d):
    c = d["Close"].values.astype(float)
    return {"o": d["Open"].values.astype(float), "h": d["High"].values.astype(float),
            "l": d["Low"].values.astype(float), "c": c, "v": d["Volume"].values.astype(float),
            "s50": pd.Series(c).rolling(50).mean().values,
            "v50": pd.Series(d["Volume"].values.astype(float)).rolling(50).mean().values,
            "wk": np.r_[(d.index[1:].isocalendar().week.values != d.index[:-1].isocalendar().week.values), True],
            "idx": d.index}


def run(x, j, s, rule):
    o, h, l, c, s50, v, v50, wk = x["o"], x["h"], x["l"], x["c"], x["s50"], x["v"], x["v50"], x["wk"]
    n = len(c)
    below = 0
    trig = None   # E4: 이탈일 저가
    for k in range(j, min(n, j + MAX_HOLD)):
        if k > j and o[k] <= s: return o[k], k, "손절"
        if l[k] <= s: return s, k, "손절"
        if trig is not None:
            if l[k] < trig: return min(o[k], trig), k, "50일선"
            trig = None
        if k == j or np.isnan(s50[k]) or k + 1 >= n:
            continue
        br = c[k] < s50[k]
        below = below + 1 if br else 0
        hit = {"E1": br, "E2": below >= 2, "E3": c[k] < s50[k] * 0.98,
               "E5": br and v[k] >= v50[k], "E6": br and wk[k]}.get(rule)
        if rule == "E4" and br:
            trig = l[k]
        if hit:
            return o[k + 1], k + 1, "50일선"
    k = min(n - 1, j + MAX_HOLD - 1)
    return c[k], k, "기간"


def main():
    t = load()
    t = t[t["method"] == "A"].copy()
    base = (t["grade"] != "C") & (t["rr"] >= 3) & (t["rs"] >= 80) & (t["dist"] >= -0.03)
    t = t[base]
    data = {"US": B.us_stocks(), "KR": B.kr_stocks()}
    rows = []
    cache = {}
    for _, r in t.iterrows():
        m, sym = r["market"], r["sym"]
        d = data[m].get(sym)
        if d is None:
            continue
        if (m, sym) not in cache:
            cache[(m, sym)] = arrays(d)
        x = cache[(m, sym)]
        j = x["idx"].searchsorted(pd.Timestamp(r["entry_date"]))
        if j >= len(x["c"]):
            continue
        p, s = float(r["entry"]), float(r["stop"])
        rec = {"market": m, "sym": sym, "year": pd.Timestamp(r["entry_date"]).year, "regime": r["regime"],
               "last_contr": r["last_contr"]}
        for rule in ["E1", "E2", "E3", "E4", "E5", "E6"]:
            xp, k, why = run(x, j, s, rule)
            ret = xp / p - 1 - COST[m]
            rec[f"R_{rule}"] = ret * p / (p - s)
            rec[f"days_{rule}"] = k - j
            if why == "50일선":
                fut = x["c"][k:k + 20]
                rec[f"ws_{rule}"] = float(len(fut) > 0 and fut.max() > xp * 1.05)
        rec["R_E7"] = (rec["R_E1"] + rec["R_E2"]) / 2
        rec["days_E7"] = (rec["days_E1"] + rec["days_E2"]) / 2
        rows.append(rec)
    v = pd.DataFrame(rows)
    out = []
    for m in ["US", "KR"]:
        mm = v[v["market"] == m]
        live = (mm["regime"] == 1) if m == "US" else (mm["last_contr"] <= 8)
        for period, msk in [("~2009", mm["year"] < 2010), ("2010~", mm["year"] >= 2010), ("실전 규칙 2010~", live & (mm["year"] >= 2010))]:
            x = mm[msk]
            for rule in ["E1", "E2", "E3", "E4", "E5", "E6", "E7"]:
                R = x[f"R_{rule}"]
                pos, neg = R[R > 0].sum(), -R[R < 0].sum()
                ws = x.get(f"ws_{rule}")
                out.append({"market": m, "period": period, "rule": rule, "n": len(R), "avgR": R.mean(), "stdR": R.std(),
                            "win": (R > 0).mean(), "PF": pos / neg if neg else np.nan,
                            "days": x[f"days_{rule}"].mean(),
                            "whipsaw": ws.mean() if ws is not None else np.nan})
    o = pd.DataFrame(out)
    o.to_csv(OUT / "whipsaw_compare.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print(o.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
