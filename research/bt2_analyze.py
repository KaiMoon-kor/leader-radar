"""bt2 결과 비교: 손익비 필터 변형 × 청산 × 구간. 연간 R(=평균R×연간 거래수)도 함께 본다."""
import numpy as np
import pandas as pd

from bt_analyze import OUT

PERIODS = [("학습 2005~14", "2005-01-01", "2015-01-01"), ("검증 2015~24", "2015-01-01", "2025-01-01"),
           ("참고 2025~", "2025-01-01", "2100-01-01")]


def st(x, col, years):
    r = x[col].dropna()
    if len(r) == 0:
        return {"n": 0}
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": len(r), "win": round((r > 0).mean(), 3), "avgR": round(r.mean(), 3), "medR": round(r.median(), 2),
            "PF": round(pos / neg, 2) if neg else None, "R/년": round(r.sum() / years, 1)}


def main():
    fs = sorted(OUT.glob("bt2_trades_*.pkl"))
    t = pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True)
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    try:
        import FinanceDataReader as fdr
        sp = set(fdr.StockListing("S&P500")["Symbol"].str.replace(".", "-", regex=False))
    except Exception:
        sp = set()
    t["sp500_now"] = t["sym"].isin(sp)
    rows = []
    for m in ["US", "KR"]:
        x0 = t[t["market"] == m]
        mk = (x0["regime"] == 1) if m == "US" else (x0["last_contr"] <= 8)
        mk_name = "지수200위" if m == "US" else "수축≤8"
        base = (x0["grade"] != "C") & (x0["rs"] >= 80) & (x0["dist"] >= -0.03)
        variants = {
            "현재: 손익비3(목표 고점캡)": base & (x0["rr_cap"] >= 3) & mk,
            "손익비3(캡 없음)": base & (x0["rr_unc"] >= 3) & mk,
            "손익비2(캡 없음)": base & (x0["rr_unc"] >= 2) & mk,
            "손익비 필터 없음": base & mk,
            f"손익비 필터 없음, {mk_name} 없음": base,
        }
        if m == "US":
            variants["(편향 확인) 현재 규칙 · 현 S&P500만"] = variants["현재: 손익비3(목표 고점캡)"] & x0["sp500_now"]
        for name, msk in variants.items():
            for pname, a, b in PERIODS:
                per = (x0["entry_date"] >= a) & (x0["entry_date"] < b)
                yrs = (min(pd.Timestamp(b), x0["entry_date"].max()) - pd.Timestamp(a)).days / 365.25
                for ex in ("E1", "E5"):
                    rows.append({"market": m, "variant": name, "period": pname, "exit": ex,
                                 **st(x0[msk & per], f"R_{ex}", yrs)})
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "bt2_compare.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(o[o["exit"] == "E5"].drop(columns="exit").to_string(index=False))


if __name__ == "__main__":
    main()
