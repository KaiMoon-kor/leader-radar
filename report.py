"""스크리너 결과 + 내러티브 점수 + 비중 계산 -> results/latest.json (대시보드용)."""
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import analysis as A
import config as C
import risk_model as RM
import data as D
import narrative as N
import valuation as V

RES = Path(__file__).parent / "results"
KQ_OFF = "코스닥 쉬는 기간"
TRADE = ["매수 검토", "매수 검토(거래량 확인)", "돌파 대기"]   # 규칙상 매수 주문을 내는 종목


def action(row, idx_above200, kq_hold=True):
    """kq_hold: 다음 거래일이 코스닥 보유 기간인가 (playbook.kosdaq_hold)"""
    st = row["state"]
    if st == "연장":
        return "추격 금지"
    rr = row["rr"]          # v5: 백테스트처럼 계획 진입가(피벗 +0.2%) 기준 손익비
    if C.RR_FILTER.get(row["market"], True) and (np.isnan(rr) or rr < C.MIN_RR):
        return "손익비 부족"
    if row["grade"] == "C":
        return "베이스 미완성"
    # 백테스트 검증 규칙
    if row["market"] == "KR" and row["contractions"] and row["contractions"][-1] > C.KR_MAX_LAST_CONTR:
        return "수축 미완성"
    cz_min = C.EV_CZ_MIN.get(row["market"])
    if cz_min and not (row.get("cz", np.nan) >= cz_min):
        return "기대값 낮음"
    if row["market"] == "US" and C.US_BLOCK_BELOW_200 and not idx_above200.get("US", True) and st != "형성 중":
        return "지수 약세 보류"
    if C.REF_ONLY.get(row["market"]) and (st.startswith("돌파") or st == "피벗 근접"):
        return "참고용"                     # 재검증 중인 시장: 매수 신호를 내지 않음
    if C.KQ_STOCK_IN_SEASON and row.get("board") == "KQ" and not kq_hold and (st.startswith("돌파") or st == "피벗 근접"):
        return KQ_OFF                       # v6.4: 코스닥 칸이 대피 중이면 코스닥 개별주도 새로 안 삼
    # 위험 등급 4·5 (risk_model.py): 코스피 종목만 매수 신호에서 제외. 등급을 못 매긴 종목(상장 1년 미만 등)은 그대로
    if row.get("board") in C.RISK_BOARDS and row.get("risk_grade", 0) > RM.MAX_GRADE and (st.startswith("돌파") or st == "피벗 근접"):
        return "위험 제외"
    if st.startswith("돌파"):
        return "매수 검토" if st == "돌파" else "매수 검토(거래량 확인)"
    if st == "피벗 근접":
        return "돌파 대기"
    return "관찰"


def chart_series(df, n=160):
    d = df.iloc[-n:]
    c = df["Close"]
    s50 = c.rolling(50).mean().iloc[-n:]
    s200 = c.rolling(200).mean().iloc[-n:]
    return {"d": [x.strftime("%m-%d") for x in d.index],
            "o": d["Open"].round(2).tolist(), "h": d["High"].round(2).tolist(),
            "l": d["Low"].round(2).tolist(), "c": d["Close"].round(2).tolist(),
            "v": d["Volume"].astype(float).tolist(),
            "s50": [None if np.isnan(x) else round(x, 2) for x in s50],
            "s200": [None if np.isnan(x) else round(x, 2) for x in s200]}


SEEN = Path(__file__).parent / "track" / "seen.json"
SEEN_DAYS = 60
SEEN_FIELDS = ["market", "symbol", "name", "sector", "rs", "state", "action", "grade", "pivot", "plan_entry", "stop",
               "stop_pct", "target1", "rr", "ev", "cz", "entry_max", "fv", "fv_label", "contractions", "base_depth",
               "base_len", "dry_up", "vol5", "base_pts", "sector_rank", "sector_leaders", "sc_sector"]


def _plain(o):
    return json.loads(json.dumps(o, default=lambda x: x.item() if hasattr(x, "item") else str(x)))


def remember_and_dropped(out, prices, today):
    """카드로 보였던 종목을 60일간 기억(track/seen.json). 오늘 후보에서 빠진 종목은 오늘 가격·차트로 갱신해 돌려준다.
    사이트는 즐겨찾기(★)한 종목만 이 목록에서 꺼내 보여 준다."""
    seen = json.loads(SEEN.read_text(encoding="utf-8")) if SEEN.exists() else {}
    now = set()
    for rec in out:
        k = f"{rec['market']}:{rec['symbol']}"
        now.add(k)
        if rec["action"] != "손익비 부족":
            seen[k] = {"last": today, "row": _plain({f: rec.get(f) for f in SEEN_FIELDS})}
    cut = (dt.date.fromisoformat(today) - dt.timedelta(days=SEEN_DAYS)).isoformat()
    seen = {k: v for k, v in seen.items() if v["last"] >= cut}
    SEEN.parent.mkdir(exist_ok=True)
    SEEN.write_text(json.dumps(seen, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    dropped = []
    for k, v in seen.items():
        if k in now:
            continue
        row = dict(v["row"])
        row["prev_action"], row["last_seen"], row["action"] = row.get("action"), v["last"], "후보 제외"
        p = prices.get(row["symbol"])
        if p is not None and len(p) >= 50:
            row["close"] = float(p["Close"].iloc[-1])
            row["sma50_now"] = float(p["Close"].rolling(50).mean().iloc[-1])
            row["chart"] = chart_series(p)
            row["fresh"] = True
        dropped.append(row)
    print("즐겨찾기용 최근 후보(오늘 제외):", len(dropped))
    return dropped


def main():
    today = dt.date.today().isoformat()
    fx = D.usdkrw()
    frames, regimes, sectors = [], {}, {}
    for m in ["kr", "us"]:
        p = RES / f"{today}_{m}_candidates.csv"
        if not p.exists():
            continue
        if p.stat().st_size > 10:   # 후보 0개면 빈 파일: 시장 환경·섹터만 반영
            df = pd.read_csv(p, dtype={"symbol": str})
            df["contractions"] = df["contractions"].map(
                lambda s: [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\)?(?:,|\])", str(s))])
            frames.append(df)
        else:
            print(f"{m.upper()} 후보 0개")
        regimes[m.upper()] = json.loads((RES / f"{today}_{m}_regime.json").read_text(encoding="utf-8"))
        sc = pd.read_csv(RES / f"{today}_{m}_sectors.csv")
        sectors[m.upper()] = sc[sc["sector"].notna() & (sc["sector"] != "기타")].head(10).to_dict("records")   # 업종 미상 묶음은 강한 업종에서 제외
    df = pd.concat(frames, ignore_index=True)
    df["rr_now"] = np.where(df["close"] > df["pivot"], df["rr_now"], np.nan)
    # 백테스트와 같은 기준 지수: 미국 S&P500 지수(^GSPC, 배당 미반영), 한국 KOSPI. 미국은 확인 안 되면(None) 보류
    # v6.5: 미국은 상승장(200일선·50일선 위)에서만 신규 매수 -> 조정장도 '지수 약세 보류'
    idx_above200 = {"US": D.us_buy_ok(regimes.get("US", {}).get("stock_gate")),
                    "KR": regimes.get("KR", {}).get("KOSPI", {}).get("above200", True)}
    kr_risk = {}
    try:
        kr_risk = RM.live()
        if kr_risk:
            RM.save(kr_risk, today)
    except Exception as e:
        print("위험 등급 실패 -> 마지막 등급 사용:", repr(e)[:150])
    kr_risk = kr_risk or RM.saved()
    df["risk_grade"] = [kr_risk.get(s, {}).get("grade", 0) if m == "KR" else 0 for m, s in zip(df["market"], df["symbol"])]
    print("한국 위험 등급:", len(kr_risk), "종목")
    import playbook as PB
    board = {c: "KQ" if "KOSDAQ" in str(mk) else "KS" for c, mk in zip(*(D.kr_listing()[k] for k in ("Code", "Market")))}
    df["board"] = [board.get(s, "KS") if m == "KR" else None for m, s in zip(df["market"], df["symbol"])]
    kq_day = PB.next_day(D.kr_index()["KOSDAQ"]["Close"].dropna().index[-1], "KR")   # 지수 배분(sleeve_targets)과 같은 날짜 기준
    kq_hold = PB.kosdaq_hold(kq_day)
    print("코스닥 개별주:", kq_day.date(), "보유 기간" if kq_hold else "쉬는 기간", df["board"].value_counts().to_dict())
    df["action"] = df.apply(lambda r: action(r, idx_above200, kq_hold), axis=1)
    # 내러티브 점수는 손익비 기준을 통과한 종목만 (조회 시간 절약)
    # 실적·수급 메모는 참고 표시용 (v5: 점수·비중에는 쓰지 않음 — 백테스트에서 수익과 관계없음)
    live = df[df["action"].isin(["매수 검토", "매수 검토(거래량 확인)", "돌파 대기", "관찰", "지수 약세 보류", "참고용", "기대값 낮음"])]
    notes = pd.DataFrame(N.score_all(live, {k: v["score"] for k, v in regimes.items()}))
    if len(notes):
        df = df.merge(notes[["symbol", "earn_note", "retail_note"]], on="symbol", how="left")

    prices = {**D.kr_prices([]), **D.us_prices([])}  # 오늘 캐시 사용

    # 적정주가: 카드로 보이는 종목만 (손익비 부족 제외)
    shown = df[df["action"] != "손익비 부족"]
    vals = {}
    if (shown["market"] == "US").any():
        ul = D.us_listing().set_index("Symbol")["Industry"]
        dv = {s: float((d["Close"] * d["Volume"]).iloc[-20:].mean()) for s, d in prices.items()
              if s in ul.index and len(d) >= 20}
        by_ind = {}
        for s, v in sorted(dv.items(), key=lambda x: -x[1]):
            by_ind.setdefault(ul.get(s), []).append(s)
    for _, r in shown.iterrows():
        if r["market"] == "KR":
            vals[r["symbol"]] = V.kr_value(r["symbol"], r["sector"], r["close"])
        else:
            vals[r["symbol"]] = V.us_value(r["symbol"], r["sector"], r["close"], by_ind.get(r["sector"], []))
    print("적정주가 계산:", len(vals), "종목")
    import dart
    disc = dart.flags(shown[shown["market"] == "KR"]["symbol"].tolist())
    print("DART 공시 플래그:", len(disc), "종목")

    out = []
    for _, r in df.iterrows():
        kr = r["market"] == "KR"
        sleeve = C.ACCOUNT_KRW_SLEEVE if kr else C.ACCOUNT_USD_SLEEVE_KRW
        rate = 1.0 if kr else fx
        # v5: 돌파 종목도 백테스트처럼 피벗 +0.2% 주문 (다음 거래일부터 5일, 시가가 +3% 넘게 뜨면 안 삼)
        entry = r["entry"]
        v = vals.get(r["symbol"], {})
        mult = C.KR_RISK_MULT_BELOW_200 if kr and not idx_above200["KR"] else 1.0
        risk = C.RISK_PCT[r["market"]] * mult if r["action"] in TRADE else 0.0
        size = A.position_size(entry, r["stop"], sleeve, risk, rate)
        rec = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.to_dict().items()}
        rec.update(v)
        rec["dart"] = disc.get(r["symbol"])
        rec["risk"] = kr_risk.get(r["symbol"]) if kr else None
        rec["ev"] = A.ev_estimate(r["market"], r.get("cz", np.nan))
        if v.get("fv") and entry > r["stop"]:
            rec["rr_value"] = round((v["fv"] - entry) / (entry - r["stop"]), 2)
        rec.update(size)
        rec["plan_entry"] = entry
        rec["entry_max"] = entry * (1 + C.ENTRY_MAX_GAP)
        p = prices.get(r["symbol"])
        rec["sma50_now"] = float(p["Close"].rolling(50).mean().iloc[-1]) if p is not None and len(p) >= 50 else None
        rec["exit_rule"] = C.EXIT_RULE
        bp = rec.get("base_pts")
        rec["base_pts"] = json.loads(bp) if isinstance(bp, str) and bp.startswith("[") else None
        rec["chart"] = chart_series(prices[r["symbol"]]) if r["symbol"] in prices else None
        out.append(rec)
    order = {"매수 검토": 0, "매수 검토(거래량 확인)": 1, "돌파 대기": 2, "참고용": 3, "지수 약세 보류": 3, "관찰": 4,
             "위험 제외": 5, KQ_OFF: 5, "기대값 낮음": 5, "수축 미완성": 6, "베이스 미완성": 7, "손익비 부족": 8, "추격 금지": 9}
    out.sort(key=lambda x: (order.get(x["action"], 10), -(x.get("ev") or 0), -(x.get("cz") or 0)))
    dropped = remember_and_dropped(out, prices, today)
    payload = {"date": today, "fx": fx, "regime": regimes, "sectors": sectors,
               "account": {"KR": C.ACCOUNT_KRW_SLEEVE, "US": C.ACCOUNT_USD_SLEEVE_KRW},
               "rules": {"min_rr": C.MIN_RR, "max_stop": C.MAX_STOP_PCT, "risk": C.RISK_PCT},
               "candidates": out, "dropped": dropped}
    (RES / "latest.json").write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
    cols = ["market", "symbol", "name", "state", "action", "rr", "cz", "ev", "risk_pct", "close", "fv", "fv_label"]
    print(pd.DataFrame(out).reindex(columns=cols).to_string())


if __name__ == "__main__":
    main()
