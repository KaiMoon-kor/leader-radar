"""results/latest.json -> site/data/latest.json (공개용: 계좌 금액·수량 제외).

수량은 폰에서 본인이 입력한 계좌 금액으로 브라우저가 계산한다.
"""
import json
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
        "fv", "fv_up", "fv_label", "fv_method", "fv_note", "rr_value", "dart", "base_pts"]


def r(x, n=4):
    return round(x, n) if isinstance(x, float) else x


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
                  "index": {k: v for k, v in g.items() if k not in ("breadth", "score")}}
    out = {
        "date": p["date"], "fx": round(p["fx"], 2), "regime": reg, "sectors": p["sectors"],
        "rules": {"min_rr": C.MIN_RR, "max_pos": C.MAX_POSITION_PCT, "exit": C.EXIT_RULE,
                  "kr_risk_mult": C.KR_RISK_MULT_BELOW_200, "version": C.RULE_VERSION, "risk": C.RISK_PCT,
                  "ev": C.EV_EST, "cz_min": C.EV_CZ_MIN, "expect": C.EXPECT},
        "candidates": rows,
    }
    # 오늘 후보에서 빠진 최근 60일 후보: 별도 파일 (즐겨찾기 종목이 빠졌을 때만 폰이 내려받음)
    dropped = [{**{k: r(c.get(k)) for k in KEEP if k in c},
                **{k: c.get(k) for k in ("prev_action", "last_seen", "fresh", "chart")}}
               for c in p.get("dropped", [])]
    (OUT / "dropped.json").write_text(json.dumps(dropped, ensure_ascii=False, separators=(",", ":"), default=str),
                                      encoding="utf-8")
    import playbook as PB
    st = PB.stages(reg)
    out["playbook"] = {"shelter": PB.SHELTER, "shelter_note": PB.SHELTER_NOTE, "even_year": PB.even_year_caution(),
                       "markets": {m: {"stage": s, "index": PB.MAIN[m][1], "actions": PB.actions(m, s)}
                                   for m, s in st.items()}}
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
    (OUT / "latest.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=str),
                                     encoding="utf-8")
    print("site data:", len(rows), "candidates", (OUT / "latest.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
