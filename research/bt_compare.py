"""개선안 비교: 학습 구간(~2009) / 검증 구간(2010~) 분리 + 포트폴리오 시뮬레이션."""
import json
from pathlib import Path

import pandas as pd

from bt_analyze import OUT, load, portfolio, stat


def rules(m):
    base = (m["grade"] != "C") & (m["rr"] >= 3) & (m["rs"] >= 80)
    near = m["dist"] >= -0.03
    reg = m["regime"] == 1
    return {
        "V0 현재 규칙": base,
        "V1 + 피벗 3% 이내만": base & near,
        "V2 + 지수 200일선 위만": base & near & reg,
        "V3 + 마지막 수축 8% 이하": base & near & (m["last_contr"] <= 8),
        "V4 V2 + 마지막 수축 8% 이하": base & near & reg & (m["last_contr"] <= 8),
        "V5 V2 + RR>=4": base & near & reg & (m["rr"] >= 4),
    }


def main():
    t = load()
    rows, port = [], []
    for mkt in ["US", "KR"]:
        for method in ["A", "B"]:
            m = t[(t["market"] == mkt) & (t["method"] == method)]
            train = m["year"] < 2010
            for name, mask in rules(m).items():
                for ex in ["X1", "X2", "X3"]:
                    a, b = stat(m[mask & train], ex), stat(m[mask & ~train], ex)
                    rows.append({"market": mkt, "entry": method, "rule": name, "exit": ex,
                                 "n_train": a.get("n"), "avgR_train": a.get("avgR"), "PF_train": a.get("PF"),
                                 "n_test": b.get("n"), "avgR_test": b.get("avgR"), "PF_test": b.get("PF"),
                                 "win_test": b.get("win")})
                    if method == "A":
                        for risk in (0.01, 0.02):
                            p = portfolio(m[mask], ex, risk=risk)
                            p2 = portfolio(m[mask & ~train], ex, risk=risk)
                            port.append({"market": mkt, "rule": name, "exit": ex, "risk": risk,
                                         "cagr_all": p.get("cagr"), "mdd_all": p.get("mdd"),
                                         "cagr_2010": p2.get("cagr"), "mdd_2010": p2.get("mdd"),
                                         "years": p.get("years")})
    r = pd.DataFrame(rows)
    p = pd.DataFrame(port)
    r.to_csv(OUT / "compare_rules.csv", index=False, encoding="utf-8-sig")
    p.to_csv(OUT / "compare_portfolio.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220)
    print(r.round(3).to_string(index=False))
    print()
    print(p.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
