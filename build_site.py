"""results/latest.json -> site/data/latest.json (공개용: 계좌 금액·수량 제외).

수량은 폰에서 본인이 입력한 계좌 금액으로 브라우저가 계산한다.
"""
import json
import math
from pathlib import Path

import config as C

ROOT = Path(__file__).parent
SRC = ROOT / "results" / "latest.json"
OUT = ROOT / "site" / "data"
OUT.mkdir(parents=True, exist_ok=True)

KEEP = ["market", "symbol", "name", "sector", "close", "rs", "sector_rank", "sector_leaders",
        "state", "action", "grade", "is_vcp", "new_high_zone", "pivot", "plan_entry", "stop", "stop_pct",
        "target1", "rr", "base_depth", "base_len", "dry_up", "vol5", "breakout_vol",
        "ev", "cz", "entry_max", "earn_note", "retail_note", "risk_pct", "sma50_now", "contractions",
        "fv", "fv_up", "fv_label", "fv_method", "fv_note", "rr_value", "dart", "base_pts", "risk", "board"]


def clean(o):
    """NaN·무한대 -> None. 하나라도 섞이면 브라우저가 JSON 전체를 못 읽어 사이트가 안 열린다 (2026-12-24 장애)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):   # np.float64 도 float
        return None
    return o


def dump(name, o):
    """site/data 파일 저장. 정리 후에도 잘못된 값이 남으면 여기서 실패 -> 배포가 멈추고 이전 사이트가 유지된다."""
    (OUT / name).write_text(json.dumps(clean(o), ensure_ascii=False, separators=(",", ":"), default=str, allow_nan=False),
                            encoding="utf-8")


def r(x, n=4):
    return round(x, n) if isinstance(x, float) else x


# 계좌 탭 '종목+수량 -> 금액' 자동 계산용 종가표 (공개 시세만, 보유 종목 정보는 넣지 않음)
US_ETF = ["SPY", "VOO", "IVV", "QQQ", "QQQM", "IWM", "DIA", "VTI", "SCHD", "SSO", "QLD", "UPRO", "TQQQ", "SPXL",
          "IEF", "TLT", "SHY", "BIL", "SGOV", "AGG", "BND", "XLP", "XLU", "XLV", "XLK", "XLE", "XLF", "SMH", "SOXX",
          "GLD", "IAU", "VEA", "VWO", "VUG", "VTV", "JEPI", "ARKK"]


def sleeves():
    """지수 배분 세 칸 목표 (playbook.sleeve_targets). 미국 시장 폭 급반등은 오늘 받은 미국 시세가 있을 때만."""
    import datetime as dt
    import data as D
    import playbook as PB
    ui, ki, vx = D.us_index(), D.kr_index(), D.vix()
    thrust = None
    if (D.CACHE / f"us_prices_{dt.date.today():%Y%m%d}.pkl").exists():
        thrust = PB.thrust_series(D.us_prices([]))
    infl = PB.inflation()
    s = PB.sleeve_targets(ui["SPY"]["Close"].dropna(), ki["KOSPI"]["Close"].dropna(), ki["KOSDAQ"]["Close"].dropna(),
                          vx, thrust, infl)
    s["_infl"] = infl
    v = vx.dropna()
    s["_vix"] = {"date": str(v.index[-1].date()), "vix": round(float(v["^VIX"].iloc[-1]), 2),
                 "vix3m": round(float(v["^VIX3M"].iloc[-1]), 2)}
    return s


def price_table(fx):
    import pandas as pd
    import data as D
    import datetime as dt
    out = {"KR": {}, "US": {}}
    today = f"{dt.date.today():%Y%m%d}"
    has = lambda name: (D.CACHE / f"{name}_{today}.pkl").exists()   # 캐시 없을 때 빈 결과가 캐시되지 않게

    def put(m, sym, name, px):
        try:
            px = float(px)
        except (TypeError, ValueError):
            return
        if math.isfinite(px) and px > 0:
            out[m][str(sym)] = [str(name or "")[:28], round(px, 2) if m == "US" else int(round(px))]
    try:                                              # 한국 주식: KRX 목록 종가, 오늘 받은 시세가 있으면 그 종가
        kl = D.kr_listing()
        for c, n, px, mk in zip(kl["Code"], kl["Name"], pd.to_numeric(kl["Close"], errors="coerce"), kl["Market"]):
            put("KR", c, n, px)
            if c in out["KR"]:                        # 포트폴리오에서 한국 개별주를 코스피·코스닥 칸으로 나누는 용도
                out["KR"][c].append("KQ" if "KOSDAQ" in str(mk) else "KS")
        for c, d in (D.kr_prices([]) if has("kr_prices") else {}).items():
            if c in out["KR"] and len(d):
                out["KR"][c][1] = int(d["Close"].iloc[-1])
    except Exception as e:
        print("종가표 KR 주식 실패:", repr(e)[:120])
    try:                                              # 한국 ETF
        import FinanceDataReader as fdr
        e = fdr.StockListing("ETF/KR")
        for c, n, px in zip(e["Symbol"], e["Name"], e["Price"]):
            put("KR", c, n, px)
    except Exception as e:
        print("종가표 KR ETF 실패:", repr(e)[:120])
    try:                                              # 미국 주식: 오늘 받은 시세 + 거래소 종목명
        names = D.us_listing().set_index("Symbol")["Name"].to_dict()
        for s, d in (D.us_prices([]) if has("us_prices") else {}).items():
            if len(d):
                put("US", s, names.get(s, ""), d["Close"].iloc[-1])
    except Exception as e:
        print("종가표 US 주식 실패:", repr(e)[:120])
    try:                                              # 미국 ETF (자주 쓰는 것)
        import yfinance as yf
        d = yf.download(US_ETF, period="10d", auto_adjust=False, progress=False, group_by="ticker")
        for s in US_ETF:
            try:
                c = D.complete_bars(d[s].dropna(), "US")["Close"]
                put("US", s, s + " ETF", c.iloc[-1])
            except Exception:
                pass
    except Exception as e:
        print("종가표 US ETF 실패:", repr(e)[:120])
    return {"fx": fx, "KR": out["KR"], "US": out["US"]}


def main():
    p = json.loads(SRC.read_text(encoding="utf-8"))
    rows = []
    for c in p["candidates"]:
        row = {k: r(c.get(k)) for k in KEEP}
        if c["action"] != "손익비 부족":
            row["chart"] = c.get("chart")
        rows.append(row)
    reg = {}
    for m, g in p["regime"].items():
        reg[m] = {"score": g["score"], "breadth": g["breadth"],
                  "index": {k: v for k, v in g.items() if k not in ("breadth", "score", "stock_gate")}}
    out = {
        "date": p["date"], "fx": round(p["fx"], 2), "regime": reg,
        "stock_gate": p["regime"].get("US", {}).get("stock_gate"), "sectors": p["sectors"],
        "rules": {"min_rr": C.MIN_RR, "max_pos": C.MAX_POSITION_PCT, "exit": C.EXIT_RULE,
                  "kr_risk_mult": C.KR_RISK_MULT_BELOW_200, "version": C.RULE_VERSION, "risk": C.RISK_PCT,
                  "ev": C.EV_EST, "cz_min": C.EV_CZ_MIN, "expect": C.EXPECT, "ref_only": C.REF_ONLY},
        "candidates": rows,
    }
    # 오늘 후보에서 빠진 최근 60일 후보: 별도 파일 (즐겨찾기 종목이 빠졌을 때만 폰이 내려받음)
    dropped = [{**{k: r(c.get(k)) for k in KEEP if k in c},
                **{k: c.get(k) for k in ("prev_action", "last_seen", "fresh", "chart")}}
               for c in p.get("dropped", [])]
    dump("dropped.json", dropped)
    import playbook as PB
    st = PB.stages(reg)
    out["playbook"] = {"shelter": PB.SHELTER, "shelter_note": PB.SHELTER_NOTE, "even_year": PB.even_year_caution(),
                       "rebalance_due": PB.rebalance_due(), "rebalance_date": str(PB.rebalance_date() or ""),
                       "markets": {m: {"stage": s, "index": PB.MAIN[m][1], "actions": PB.actions(m, s)}
                                   for m, s in st.items()}}
    try:                                              # 지수 배분 세 칸 (미국·코스피·코스닥)
        out["playbook"]["sleeves"] = sleeves()
    except Exception as e:
        print("지수 배분 계산 실패:", repr(e)[:200])
    rv = ROOT / "results" / "review.json"
    if rv.exists():
        out["review"] = json.loads(rv.read_text(encoding="utf-8"))
    lg = ROOT / "track" / "signals.csv"
    if lg.exists():
        import pandas as pd
        t = pd.read_csv(lg, dtype={"symbol": str})
        t = t[t["taken"] == 1].sort_values("sig_date", ascending=False).head(40)
        keep = ["sig_date", "market", "symbol", "name", "action", "status", "entry_date", "entry_px",
                "exit_date", "exit_reason", "R", "days"]
        out["track"] = json.loads(t[keep].to_json(orient="records", force_ascii=False))
    try:                                              # 내러티브 지도 (story.py): 업종 신호 + 내러티브 + 후보 배지
        import pandas as pd
        import story as ST
        sp = ROOT / "track" / "industry_signals.json"  # 시장마다 그 시장 시세를 받은 실행에서만 갱신 (track/ 은 워크플로가 커밋)
        saved = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
        for m, t in ST.live_signals().items():
            saved[m] = {"date": p["date"], "rows": json.loads(
                t[["n", "r3", "r6", "share_ratio", "state"]].round(4).to_json(orient="index", force_ascii=False))}
        sp.write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        sig = {}
        for m, v in saved.items():
            t = pd.DataFrame(v["rows"]).T
            for c in ("n", "r3", "r6", "share_ratio"):
                t[c] = pd.to_numeric(t[c], errors="coerce")
            t["p5"] = t["state"] == "초기 신호"
            sig[m] = t
        # 내러티브 소속 종목(후보 아니어도) + 차트: 매일 시세로. 시세 없는 시장은 마지막 목록 유지 (차트는 없음)
        mp = ROOT / "track" / "narrative_members.json"
        msaved = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        mem, charts = ST.live_members()
        for sid, v in mem.items():
            for m, rs_ in v.items():
                cs = {r["symbol"] for r in rows if r.get("market") == m}   # 후보는 순위와 상관없이 남김 (3개월 수익 표시용)
                msaved.setdefault(sid, {})[m] = {"date": p["date"], "rows": [r for i, r in enumerate(rs_) if i < 30 or r["symbol"] in cs]}
        mp.write_text(json.dumps(msaved, ensure_ascii=False), encoding="utf-8")
        nar = ST.build(pd.DataFrame(rows), sig, {sid: {m: x["rows"] for m, x in v.items()} for sid, v in msaved.items()})
        nar["signal_dates"] = {m: v["date"] for m, v in saved.items()}
        nar["member_dates"] = {m: max((x[m]["date"] for x in msaved.values() if m in x), default=None) for m in ("US", "KR")}
        shown = {f"{m}:{x['symbol']}" for s in nar["stories"] for m in ("US", "KR") if m in s for x in s[m]["stocks"]
                 if not x.get("cand") or x["action"] == "손익비 부족"}
        dump("narrative_charts.json", {k: v for k, v in charts.items() if k in shown})   # latest.json 에 차트가 없는 표시 종목만
        out["narrative"] = nar
    except Exception as e:
        print("내러티브 지도 실패:", repr(e)[:200])
    dump("latest.json", out)
    pt = price_table(round(p["fx"], 2))
    pt["date"] = p["date"]
    dump("prices.json", pt)
    print("종가표:", len(pt["KR"]), "KR ·", len(pt["US"]), "US", (OUT / "prices.json").stat().st_size // 1024, "KB")
    print("site data:", len(rows), "candidates", (OUT / "latest.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
