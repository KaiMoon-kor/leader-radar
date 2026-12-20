"""백테스트 거래 분석: 규칙 변형 비교 + 포트폴리오 시뮬레이션."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "results" / "backtest"
EXITS = ["X1", "X2", "X3", "X4"]


def load():
    fs = sorted(OUT.glob("trades_*.pkl"))
    t = pd.concat([pd.read_pickle(f) for f in fs], ignore_index=True)
    t["year"] = pd.to_datetime(t["entry_date"]).dt.year
    return t


def stat(df, ex):
    r = df[f"R_{ex}"].dropna()
    if len(r) == 0:
        return {"n": 0}
    pos, neg = r[r > 0].sum(), -r[r < 0].sum()
    return {"n": len(r), "win": (r > 0).mean(), "avgR": r.mean(), "medR": r.median(),
            "PF": pos / neg if neg > 0 else np.nan, "days": df[f"days_{ex}"].mean(),
            "ret": df[f"ret_{ex}"].mean()}


def table(t, groups: dict, ex):
    rows = []
    for name, m in groups.items():
        rows.append({"rule": name, **stat(t[m], ex)})
    return pd.DataFrame(rows)


def portfolio(t, ex, risk=0.01, max_pos=8, cap=0.25):
    """주간 신호 순서대로 진입, 동시 보유 max_pos, 1회 리스크 risk, 종목당 비중 cap."""
    t = t.sort_values(["entry_date", "rs"], ascending=[True, False])
    eq = 1.0
    open_ = []      # (exit_date, pnl_fraction_of_equity_at_entry * equity_at_entry, value)
    curve = []
    for _, r in t.iterrows():
        d = r["entry_date"]
        still = []
        for x in open_:
            if x[0] <= d:
                eq += x[1]; curve.append((x[0], eq))
            else:
                still.append(x)
        open_ = still
        if len(open_) >= max_pos:
            continue
        used = sum(x[2] for x in open_)
        risk_amt = eq * risk
        value = risk_amt / r["stop_pct"]
        if value > eq * cap:
            value = eq * cap; risk_amt = value * r["stop_pct"]
        if used + value > eq:
            continue
        open_.append((r[f"exit_date_{ex}"], r[f"R_{ex}"] * risk_amt, value))
    for x in sorted(open_):
        eq += x[1]; curve.append((x[0], eq))
    if not curve:
        return {}
    c = pd.Series([e for _, e in curve], index=pd.to_datetime([d for d, _ in curve])).sort_index()
    yrs = max((c.index[-1] - pd.to_datetime(t["entry_date"].min())).days / 365.25, 1)
    cagr = c.iloc[-1] ** (1 / yrs) - 1
    mdd = (c / c.cummax().clip(lower=1) - 1).min()
    return {"final": c.iloc[-1], "cagr": cagr, "mdd": mdd, "years": yrs}


def main():
    t = load()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    fmt = lambda d: d.round({"win": 3, "avgR": 3, "medR": 2, "PF": 2, "days": 0, "ret": 4})
    for mkt in sorted(t["market"].unique()):
        for method in ["A", "B"]:
            m = t[(t["market"] == mkt) & (t["method"] == method)]
            base = (m["grade"] != "C") & (m["rr"] >= 3) & (m["rs"] >= 80)
            print(f"\n######## {mkt} 진입 {method}  (전체 신호 {len(m)}, 현재 규칙 통과 {base.sum()}) ########")
            # 청산 방식 비교 (현재 규칙)
            print("-- 청산 방식 (현재 진입 규칙)")
            print(fmt(pd.DataFrame([{"exit": ex, **stat(m[base], ex)} for ex in EXITS])).to_string(index=False))
            for ex in ["X1", "X3"]:
                g = {
                    "현재 규칙 (A/B등급, RR>=3, RS>=80)": base,
                    "등급 무시": (m["rr"] >= 3) & (m["rs"] >= 80),
                    "A등급(VCP)만": (m["grade"] == "A") & (m["rr"] >= 3) & (m["rs"] >= 80),
                    "RR>=2": (m["grade"] != "C") & (m["rr"] >= 2) & (m["rs"] >= 80),
                    "RR>=4": base & (m["rr"] >= 4),
                    "RS>=90": base & (m["rs"] >= 90),
                    "RS 70~80": (m["grade"] != "C") & (m["rr"] >= 3) & (m["rs"] >= 70) & (m["rs"] < 80),
                    "지수 200일선 위": base & (m["regime"] == 1),
                    "지수 200일선 아래": base & (m["regime"] == 0),
                    "신고가 영역": base & m["new_high"],
                    "저항 아래": base & ~m["new_high"],
                    "손절폭 <=5%": base & (m["stop_pct"] <= 0.05),
                    "손절폭 5~8%": base & (m["stop_pct"] > 0.05),
                    "베이스 깊이 <=20%": base & (m["base_depth"] <= 0.20),
                    "베이스 깊이 20~35%": base & (m["base_depth"] > 0.20),
                    "마지막 수축 <=8%": base & (m["last_contr"] <= 8),
                    "거래량 건조 <0.8": base & (m["dry_up"] < 0.8),
                    "거래량 건조 >=0.8": base & (m["dry_up"] >= 0.8),
                    "피벗 3% 이내 신호": base & (m["dist"] >= -0.03),
                    "피벗 3~5% 아래 신호": base & (m["dist"] < -0.03),
                }
                if method == "A":
                    g["돌파일 거래량>=1.5배(사후)"] = base & (m["vol_ratio"] >= 1.5)
                print(f"-- 규칙 변형 비교 (청산 {ex})")
                print(fmt(table(m, g, ex)).to_string(index=False))
            dec = (m.loc[base, "year"] // 10 * 10)
            print("-- 연대별 (청산 X3)")
            print(fmt(pd.DataFrame([{"decade": d, **stat(m[base & (m["year"] // 10 * 10 == d)], "X3")}
                                    for d in sorted(dec.unique())])).to_string(index=False))


if __name__ == "__main__":
    main()
