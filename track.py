"""실전 추적 (가상 매매 기록). 매 실행마다 신호를 기록하고, 시스템 규칙대로 결과를 다시 계산한다.

기록 대상
- 매수 검토 / 매수 검토(거래량 확인) / 돌파 대기  -> taken=1 (규칙상 매수했을 거래)
- 지수 약세 보류                                   -> taken=0 (필터가 막은 거래: 필터 효과 검증용)
같은 종목이 대기/보유 중이면 새로 기록하지 않는다. 같은 자리(손절·진입가 거의 같음)는 한 번만 기록한다.

규칙 (rule_version 별로 고정)
- 진입 (v5, 백테스트와 동일, 모든 신호 공통): 진입가 = 피벗 +0.2%. 신호 다음 거래일부터 5일 동안
  시가 > 진입가 +3% 이면 포기('미발동'), 시가 >= 진입가면 시가, 장중 고가가 진입가에 닿으면 진입가.
- 청산: 손절가 터치 즉시(갭이면 시가) / 거래량 50일 평균 이상인 날 종가 50일선 이탈 -> 다음 날 시가.
- R = (청산/진입 - 1 - 비용) × 진입 / (진입 - 손절). 비용 미국 0.2%, 한국 0.5%.
결과는 신호일부터 시세로 매번 다시 계산하므로(결정적) 중간 상태가 꼬이지 않는다.
"""
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import playbook as PB

ROOT = Path(__file__).parent
LOG = ROOT / "track" / "signals.csv"
SRC = ROOT / "results" / "latest.json"
TAKE = ["매수 검토", "매수 검토(거래량 확인)", "돌파 대기"]
SHADOW = ["지수 약세 보류", "기대값 낮음", "참고용", "위험 제외", "코스닥 쉬는 기간"]   # 규칙이 막은 신호: 필터 효과 검증용으로 따로 추적
COST = {"US": 0.002, "KR": 0.005}
COLS = ["id", "rule_version", "sig_date", "market", "symbol", "name", "action", "taken", "grade", "conf", "ev", "cz",
        "risk_pct", "fv_label", "dart_neg", "rr", "plan_entry", "stop", "target1",
        "status", "entry_date", "entry_px", "exit_date", "exit_px", "exit_reason", "R", "days", "board"]


def history(market, symbol, start):
    start = (pd.Timestamp(start) - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    if market == "KR":
        import FinanceDataReader as fdr
        d = fdr.DataReader(symbol, start)
    else:
        import yfinance as yf
        d = yf.download(symbol, start=start, auto_adjust=True, progress=False, multi_level_index=False)
    import data as D
    return D.complete_bars(d[["Open", "High", "Low", "Close", "Volume"]].dropna(), market)


def simulate(r, d):
    """한 신호의 결과 dict."""
    sig = pd.Timestamp(r["sig_date"])
    o, h, l, c, v = (d[k].values.astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))
    s50 = d["Close"].rolling(50).mean().values
    v50 = d["Volume"].astype(float).rolling(50).mean().values
    idx = d.index
    # 신호를 만든 데이터의 마지막 봉. sig_date 는 한국 날짜라, 미국은 그 전날까지의 봉으로 판단한 신호다
    # (한국 아침·저녁 실행 모두 미국 장은 아직 그날 열리지 않음). 한국은 장 마감 후 실행이라 당일 봉.
    i0 = idx.searchsorted(sig, side="left" if r["market"] == "US" else "right") - 1
    if i0 < 0:
        return {"status": "대기"}
    p, s = float(r["plan_entry"]), float(r["stop"])
    # 진입 (백테스트 bt2.py 와 동일): 신호 다음 거래일부터 5일 동안, 시가가 진입가 +3% 넘게 뜨면 포기,
    # 시가가 진입가 이상이면 시가 체결, 아니면 장중 고가가 진입가에 닿을 때 진입가 체결.
    # (알림은 장 마감 뒤 오므로 신호일 종가에는 살 수 없다)
    j = px = None
    for k in range(i0 + 1, min(len(c), i0 + 1 + C.ENTRY_VALID_DAYS)):
        if r.get("board") == "KQ" and int(r["taken"]) == 1 and C.KQ_STOCK_IN_SEASON and not PB.kosdaq_hold(idx[k]):
            return {"status": "미발동"}            # v6.4: 4월 말 신호는 4월 안에 체결된 것만
        if o[k] > p * (1 + C.ENTRY_MAX_GAP):
            return {"status": "미발동"}
        if o[k] >= p:
            j, px = k, o[k]
            break
        if h[k] >= p:
            j, px = k, p
            break
    if j is None:
        return {"status": "미발동" if len(c) - 1 >= i0 + C.ENTRY_VALID_DAYS else "대기"}
    if px <= s * 1.005:
        return {"status": "미발동"}
    out = {"status": "보유", "entry_date": str(idx[j].date()), "entry_px": round(px, 4)}
    for k in range(j, len(c)):
        ex = None
        if k > j and o[k] <= s:
            ex = (o[k], k, "손절")
        elif l[k] <= s:
            ex = (s, k, "손절")
        elif k > j and c[k] < s50[k] and v[k] >= v50[k]:
            if k + 1 < len(c):
                ex = (o[k + 1], k + 1, "50일선")
            else:
                out["exit_reason"] = "50일선 이탈 (내일 시가 매도)"
        if ex:
            xp, xk, why = ex
            ret = xp / px - 1 - COST[r["market"]]
            out.update(status="종료", exit_date=str(idx[xk].date()), exit_px=round(xp, 4), exit_reason=why,
                       R=round(ret * px / (px - s), 3), days=int(xk - j))
            return out
    ret = c[-1] / px - 1 - COST[r["market"]]
    out.update(R=round(ret * px / (px - s), 3), days=int(len(c) - 1 - j))   # 미실현
    return out


def load_log():
    if LOG.exists():
        return pd.read_csv(LOG, dtype={"symbol": str})
    return pd.DataFrame(columns=COLS)


def same_setup(log, c):
    """같은 종목·같은 자리(손절가 0.5% 이내 또는 진입가 2% 이내)가 이미 기록돼 있으면 True.
    돌파 뒤 '미발동'으로 끝난 종목이 다음 날에도 후보에 남아 같은 자리로 또 기록되는 것을 막는다.
    새 베이스(손절·진입가가 달라짐)면 새 기록."""
    if not len(log):
        return False
    taken = int(c["action"] in TAKE)
    x = log[(log["market"] == c["market"]) & (log["symbol"].astype(str) == str(c["symbol"]))
            & (log["taken"].astype(int) == taken)]
    for _, r in x.iterrows():
        try:
            if abs(float(r["stop"]) / float(c["stop"]) - 1) < 0.005 or \
                    abs(float(r["plan_entry"]) / float(c["plan_entry"]) - 1) < 0.02:
                return True
        except (TypeError, ValueError, ZeroDivisionError):
            continue
    return False


RESULT = ["status", "entry_date", "entry_px", "exit_date", "exit_px", "exit_reason", "R", "days"]


def main():
    LOG.parent.mkdir(exist_ok=True)
    log = load_log()
    p = json.loads(SRC.read_text(encoding="utf-8"))
    date = p["date"]
    op = log[log["status"].isin(["대기", "보유"])] if len(log) else log
    active_all = set(op["symbol"]) if len(op) else set()
    active_taken = set(op[op["taken"].astype(int) == 1]["symbol"]) if len(op) else set()
    new = []
    for c in p["candidates"]:
        if c["action"] not in TAKE + SHADOW:
            continue
        # 실제 매수 신호는 '보류(그림자)' 기록이 열려 있어도 따로 기록한다 (지수 회복 뒤 신호가 누락되지 않게)
        if c["symbol"] in (active_taken if c["action"] in TAKE else active_all):
            continue
        if same_setup(log, c):
            continue
        rid = f"{date}_{c['market']}_{c['symbol']}"
        if len(log) and rid in set(log["id"]):
            continue
        new.append({"id": rid, "rule_version": C.RULE_VERSION, "sig_date": date, "market": c["market"],
                    "symbol": c["symbol"], "name": c["name"], "action": c["action"],
                    "taken": int(c["action"] in TAKE), "grade": c.get("grade"), "ev": c.get("ev"), "cz": c.get("cz"),
                    "risk_pct": c.get("risk_pct"), "fv_label": c.get("fv_label"),
                    "dart_neg": int(any(x.get("tone") == "악재" for x in (c.get("dart") or []))),
                    "rr": c.get("rr"),
                    "plan_entry": c["plan_entry"], "stop": c["stop"], "target1": c.get("target1"),
                    "status": "대기", "board": c.get("board")})
    if new:
        log = pd.DataFrame(new) if log.empty else pd.concat([log, pd.DataFrame(new)], ignore_index=True)
    # 열린 기록 재계산
    for i, r in log.iterrows():
        if r["status"] not in ("대기", "보유"):
            continue
        try:
            d = history(r["market"], r["symbol"], r["sig_date"])
            res = simulate(r, d)
            for k in RESULT:                 # 이전 계산값이 남지 않게 (예: 보유 -> 미발동이면 진입·R 지움)
                log.at[i, k] = res.get(k, np.nan)
        except Exception as e:
            print("추적 실패", r["symbol"], e)
    log = log.reindex(columns=COLS)
    log.to_csv(LOG, index=False, encoding="utf-8-sig")
    print(f"추적: 신규 {len(new)} · 대기 {(log['status'] == '대기').sum()} · 보유 {(log['status'] == '보유').sum()} "
          f"· 종료 {(log['status'] == '종료').sum()} · 미발동 {(log['status'] == '미발동').sum()}")


if __name__ == "__main__":
    main()
