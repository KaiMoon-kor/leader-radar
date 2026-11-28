"""재현 검증: 2025-01 ~ 현재, 매주 마지막 거래일에 '그날까지의 데이터만'으로 실전 스크리너를 다시 돌려
나왔을 추천을 만들고, 이후 실제 주가로 결과를 계산한다 (track.simulate 와 같은 진입·청산 규칙).

백테스트(bt_*.py)와 다른 점
- 유니버스: S&P500/한국 대형주가 아니라 실전과 같은 전 종목 + 유동성 필터 (그 시점 거래대금 기준)
- 판단: report.action 과 같은 코드 (지수 필터, 한국 수축 8%, 손익비 3, 등급 C 제외)
한계
- 현재 상장 종목만 (상장폐지 종목 없음 -> 생존 편향 일부)
- 미국 시총 하한($2B)은 과거 값을 못 구해 생략, 거래대금 필터만 적용
- 신뢰도(내러티브) 과거값 재현 불가 -> 비중 대신 1R 단위 성과만 측정
- 규칙 일부는 2010~2026 백테스트로 골랐으므로 2025~2026이 완전한 미지 구간은 아님
- 주 1회 판정 (실전은 매일)
"""
import json

import numpy as np
import pandas as pd

import analysis as A
import config as C
import replay_data as RD
import report as RP
import track as T
from bt_analyze import OUT

START = "2025-01-01"


def above200(idx_df, d):
    c = idx_df["Close"].loc[:d]
    return bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1])


def week_ends(idx):
    s = pd.Series(idx, index=idx)
    s = s[s >= START]
    return s.groupby(s.dt.to_period("W")).max().tolist()


def screen_at(P, m, d, idx_above):
    min_val = C.KR_MIN_VALUE if m == "KR" else C.US_MIN_DOLLAR_VOL
    cut = {}
    for s, df in P.items():
        x = df.loc[:d]
        if len(x) < 253 or x.index[-1] < d - pd.Timedelta(days=5):
            continue
        if float((x["Close"] * x["Volume"]).iloc[-20:].mean()) < min_val:
            continue
        cut[s] = x
    rs = pd.Series({s: A.rs_raw(x["Close"].astype(float)) for s, x in cut.items()}).dropna()
    rs_pct = rs.rank(pct=True) * 100
    rows = []
    for s in rs_pct[rs_pct >= C.RS_MIN].index:
        x = cut[s].astype(float)
        tt = A.trend_template(x)
        if not tt["ok"]:
            continue
        base = A.analyze_base(x)
        if base is None:
            continue
        rr = A.risk_reward(base, tt["hi52"], float(x["High"].max()))
        close = float(x["Close"].iloc[-1])
        row = {"market": m, "symbol": s, "close": close, "rs": float(rs_pct[s]), "grade": A.grade(base),
               **base, **rr}
        row["rr_now"] = A.rr_from(close, rr["stop"], rr["target1"]) if close > base["pivot"] else np.nan
        row["contractions"] = [float(v) for v in (base.get("contractions") or [])]
        row["action"] = RP.action(row, idx_above)
        rows.append(row)
    return rows


def main():
    I = RD.index()
    P = {"US": RD.us(), "KR": RD.kr()}
    ref = {"US": I["US"]["SPY"], "KR": I["KR"]["KOSPI"]}
    recs = []
    for m in ["KR", "US"]:
        active_until = {}
        dates = week_ends(ref[m].index)
        for d in dates:
            idx_above = {"US": above200(I["US"]["SPY"], d), "KR": above200(I["KR"]["KOSPI"], d)}
            for r in screen_at(P[m], m, d, idx_above):
                if r["action"] not in T.TAKE + T.SHADOW:
                    continue
                if active_until.get(r["symbol"], pd.Timestamp.min) >= d:
                    continue
                entry = r["close"] if str(r["state"]).startswith("돌파") else r["entry"]
                sig = {"sig_date": d, "market": m, "symbol": r["symbol"], "action": r["action"],
                       "plan_entry": entry, "stop": r["stop"]}
                res = T.simulate(sig, P[m][r["symbol"]].astype(float))
                end = pd.Timestamp(res.get("exit_date") or (d + pd.Timedelta(days=8) if res["status"] == "미발동"
                                                            else pd.Timestamp.max.normalize()))
                active_until[r["symbol"]] = end
                recs.append({**sig, "taken": int(r["action"] in T.TAKE), "grade": r["grade"], "rs": r["rs"],
                             "rr": r["rr_now"] if str(r["state"]).startswith("돌파") else r["rr"],
                             "idx_above200": idx_above[m], **res})
            print(m, d.date(), len(recs), flush=True)
    v = pd.DataFrame(recs)
    v.to_csv(OUT / "replay_trades.csv", index=False, encoding="utf-8-sig")

    def st(x):
        r = x["R"].astype(float).dropna()
        if len(r) == 0:
            return {"n": 0}
        pos, neg = r[r > 0].sum(), -r[r < 0].sum()
        return {"n": len(r), "win": round((r > 0).mean(), 3), "avgR": round(r.mean(), 3), "medR": round(r.median(), 3),
                "PF": round(pos / neg, 2) if neg else None, "sumR": round(r.sum(), 1), "days": round(x["days"].mean(), 1)}
    out = []
    for m in ["KR", "US"]:
        x = v[v["market"] == m]
        for lab, msk in [("매수 신호(종료)", (x["taken"] == 1) & (x["status"] == "종료")),
                         ("매수 신호(보유 중, 미실현)", (x["taken"] == 1) & (x["status"] == "보유")),
                         ("매수 신호(종료+미실현)", (x["taken"] == 1) & x["status"].isin(["종료", "보유"])),
                         ("지수필터로 막은 신호(종료+미실현)", (x["taken"] == 0) & x["status"].isin(["종료", "보유"])),
                         ("2025 상반기", (x["taken"] == 1) & x["status"].isin(["종료", "보유"]) & (x["sig_date"] < "2025-07-01")),
                         ("2025 하반기", (x["taken"] == 1) & x["status"].isin(["종료", "보유"]) & (x["sig_date"] >= "2025-07-01") & (x["sig_date"] < "2026-01-01")),
                         ("2026", (x["taken"] == 1) & x["status"].isin(["종료", "보유"]) & (x["sig_date"] >= "2026-01-01")),
                         ("A등급(VCP)", (x["taken"] == 1) & x["status"].isin(["종료", "보유"]) & (x["grade"] == "A")),
                         ("B등급", (x["taken"] == 1) & x["status"].isin(["종료", "보유"]) & (x["grade"] == "B"))]:
            out.append({"market": m, "group": lab, **st(x[msk])})
        t = x[x["taken"] == 1]
        out.append({"market": m, "group": "미발동 비율", "n": int((t["status"] == "미발동").sum()),
                    "win": round((t["status"] == "미발동").mean(), 3) if len(t) else None})
    o = pd.DataFrame(out)
    o.to_csv(OUT / "replay_summary.csv", index=False, encoding="utf-8-sig")
    bench = {m: round(float(ref[m]["Close"].iloc[-1] / ref[m]["Close"].loc[START:].iloc[0] - 1), 3) for m in ref}
    pd.set_option("display.width", 200)
    print(o.to_string(index=False))
    print("같은 기간 지수 수익률:", bench)
    (OUT / "replay_bench.json").write_text(json.dumps(bench), encoding="utf-8")


if __name__ == "__main__":
    main()
