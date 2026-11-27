"""results/latest.json -> 대시보드 업로드용 JSON 3종 (results/dash/)."""
import json
from pathlib import Path

RES = Path(__file__).parent / "results"
OUT = RES / "dash"
OUT.mkdir(exist_ok=True)

KEEP = ["market", "symbol", "name", "sector", "close", "rs", "sector_rank", "sector_leaders",
        "state", "action", "grade", "is_vcp", "new_high_zone", "pivot", "plan_entry", "stop", "stop_pct",
        "target1", "target2", "rr", "rr_now", "base_depth", "base_len", "dry_up", "breakout_vol",
        "conf", "sc_sector", "sc_earn", "sc_news", "sc_market", "sc_retail",
        "earn_note", "retail_note", "news_note", "risk_pct", "shares", "amount_krw", "weight", "loss_krw",
        "sma50_now"]


def r(x, n=4):
    return round(x, n) if isinstance(x, float) else x


def main():
    p = json.loads((RES / "latest.json").read_text(encoding="utf-8"))
    rows = []
    for c in p["candidates"]:
        row = {k: r(c.get(k)) for k in KEEP}
        row["contractions"] = " → ".join(f"{x:g}%" for x in (c.get("contractions") or []))
        # 손익비 부족 종목은 차트 생략 (파일 크기)
        row["chart"] = (None if c["action"] == "손익비 부족"
                        else json.dumps(c.get("chart"), separators=(",", ":")))
        row["date"] = p["date"]
        rows.append(row)
    (OUT / "candidates.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

    reg = []
    for m, g in p["regime"].items():
        for k, v in g.items():
            if k in ("breadth", "score"):
                continue
            reg.append({"market": m, "index": k, "close": r(v["close"], 2), "above50": v["above50"],
                        "above200": v["above200"], "chg20": r(v["chg20"])})
        b = g["breadth"]
        reg.append({"market": m, "index": "시장 폭", "pct_above50": r(b["pct_above50"]),
                    "new_highs": b["new_highs"], "new_lows": b["new_lows"], "universe": b["universe"],
                    "score": g["score"]})
    (OUT / "regime.json").write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")

    sec = []
    for m, lst in p["sectors"].items():
        for i, s in enumerate(lst):
            sec.append({"market": m, "rank": i + 1, "sector": s["sector"], "avg_rs": r(s["mean"], 1),
                        "count": int(s["count"])})
    (OUT / "sectors.json").write_text(json.dumps(sec, ensure_ascii=False), encoding="utf-8")
    print("exported", len(rows), "candidates", sum(len(x) for x in [rows]))


if __name__ == "__main__":
    main()
