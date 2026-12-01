"""거래량 필터 최적화: 현재 규칙(v4) 위에 거래량 조건 하나를 더할 때 어떤 지표·기준값이 좋은가.

과최적화 방지: 기준값은 학습 구간(2005~14)에서만 고르고, 검증(2015~24)·참고(2025~)에서 확인한다.
지표 (신호일 기준, 50일 = 오늘 포함 최근 50거래일):
  vr3/vr5/vr10/vr20  최근 N일 평균 거래량 ÷ 50일 평균 (작을수록 마름)
  vmin10            최근 10일 중 가장 적은 거래량 ÷ 50일 평균
  ud50 / ud20       상승일 거래량 합 ÷ 하락일 거래량 합 (클수록 매집)
"""
import numpy as np
import pandas as pd

import bt_vcp as V
from bt_analyze import OUT

P = [("학습", "2005", "2015"), ("검증", "2015", "2025"), ("참고", "2025", "2100")]
GRID = {
    "vr3": ("<", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]),
    "vr5": ("<", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2]),
    "vr10": ("<", [0.6, 0.7, 0.8, 0.9, 1.0, 1.1]),
    "vr20": ("<", [0.7, 0.8, 0.9, 1.0, 1.1]),
    "vmin10": ("<", [0.3, 0.4, 0.5, 0.6, 0.7]),
    "ud50": (">", [0.8, 1.0, 1.2, 1.4, 1.6, 2.0]),
    "ud20": (">", [0.8, 1.0, 1.2, 1.5, 2.0]),
}


def stat(y):
    return len(y), (y.mean() if len(y) else np.nan), (y.std() / np.sqrt(len(y)) if len(y) > 1 else np.nan)


def main():
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    rows = []
    for m in ("US", "KR"):
        x = t[t["market"] == m]
        cur = V.current(x, m)
        per = {p: (x["entry_date"] >= a) & (x["entry_date"] < b) for p, a, b in P}
        base = {p: stat(x[cur & per[p]]["R_E5"]) for p in per}
        for f, (op, ths) in GRID.items():
            for th in ths:
                msk = cur & ((x[f] < th) if op == "<" else (x[f] > th))
                r = {"market": m, "지표": f, "조건": f"{op}{th}"}
                for p in per:
                    n, mu, se = stat(x[msk & per[p]]["R_E5"])
                    r[f"{p}_n"], r[f"{p}_avgR"], r[f"{p}_개선"] = n, round(mu, 3), round(mu - base[p][1], 3)
                    r[f"{p}_남는비율"] = round(n / base[p][0], 2) if base[p][0] else np.nan
                rows.append(r)
        print(m, "현재 규칙", {p: (v[0], round(v[1], 3)) for p, v in base.items()})
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "bt_vol.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["market", "지표", "조건"] + [f"{p}_{k}" for p, _, _ in P for k in ("n", "avgR", "개선")]
    u = o[o["market"] == "US"]
    print(u[cols].to_string(index=False))
    # 학습 구간 기준 선택: 거래가 40% 이상 남는 것 중 학습 개선이 가장 큰 것
    pick = u[u["학습_남는비율"] >= 0.4].sort_values("학습_개선", ascending=False).head(8)
    print("\n학습 구간에서 고른 상위 (거래 40% 이상 유지):")
    print(pick[cols].to_string(index=False))


if __name__ == "__main__":
    main()
