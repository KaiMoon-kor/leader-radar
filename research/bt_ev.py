"""신뢰도 -> 기대값(EV) 점수 재설계용 데이터·지표 검증.

목표: 후보 종목마다 '거래당 기대 R'을 추정해 비중에 쓴다.
방법
- 데이터: bt2.py 거래 중 현재 규칙(v4) 통과 거래 + 업종·시장 점수(bt_conf) + 미국 실적(bt_earn).
- 각 지표의 순위상관(스피어만)을 학습(2005~14) / 검증(2015~24) / 참고(2025~)로 따로 본다.
- 기대값 기준: 평균 R(원값). 이상치 영향을 보려고 R 을 [-1.5, 10] 으로 자른 평균도 같이 본다.
"""
import numpy as np
import pandas as pd

import bt_vcp as V
from bt_analyze import OUT

P = [("학습", "2005", "2015"), ("검증", "2015", "2025"), ("참고", "2025", "2100")]


def dataset(m):
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    t["sig_date"] = pd.to_datetime(t["sig_date"])
    x = t[t["market"] == m]
    x = x[V.current(x, m)].copy()
    c = pd.read_pickle(OUT / f"bt_conf_{m}.pkl")[["sym", "sig_date", "sc_sector", "sc_market"]]
    c["sig_date"] = pd.to_datetime(c["sig_date"])
    x = x.merge(c, on=["sym", "sig_date"], how="left")
    if m == "US":
        e = pd.read_pickle(OUT / "bt_earn_US.pkl")[["sym", "sig_date", "sc_earn", "op_yoy", "rev_yoy", "eps_yoy"]]
        e["sig_date"] = pd.to_datetime(e["sig_date"])
        x = x.merge(e, on=["sym", "sig_date"], how="left")
    x["n_contr"] = x["contr"].map(len)
    x["first_contr"] = x["contr"].map(lambda c: c[0] if len(c) else np.nan)
    x["rr"] = x["rr_unc"] if m == "US" else x["rr_cap"]
    x["period"] = np.select([x["entry_date"] < "2015", x["entry_date"] < "2025"], ["학습", "검증"], "참고")
    x["Rw"] = x["R_E5"].clip(-1.5, 10)
    return x


FEATS = ["rs", "dist", "rr", "stop_pct", "last_contr", "first_contr", "n_contr", "depth", "base_len", "dry_up",
         "vr5", "bo_vol", "atrp", "ret21", "hi52p", "max21", "r2_126", "fip", "resid_mom", "rsl_p", "vol_yr",
         "sc_sector", "sc_market", "sc_earn", "op_yoy", "rev_yoy"]


def main():
    for m in ("US", "KR"):
        x = dataset(m)
        print(f"\n===== {m} 거래 {len(x)}  기간별 평균R:",
              {p: round(x.loc[x.period == p, "R_E5"].mean(), 2) for p, _, _ in P})
        rows = []
        for f in FEATS:
            if f not in x or x[f].notna().sum() < 30:
                continue
            r = {"지표": f}
            for p, _, _ in P:
                y = x.loc[x.period == p, [f, "R_E5"]].dropna()
                r[p] = round(y[f].rank().corr(y["R_E5"].rank()), 3) if len(y) > 10 else np.nan
                r[p + "_n"] = len(y)
            rows.append(r)
        o = pd.DataFrame(rows)
        o["같은부호"] = np.sign(o["학습"]).eq(np.sign(o["검증"])) & np.sign(o["학습"]).eq(np.sign(o["참고"]))
        print(o.to_string(index=False))


if __name__ == "__main__":
    main()
