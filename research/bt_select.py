"""후보 중 더 나은 종목 고르기: 논문·실전 지표를 현재 규칙(v4) 거래에 대고 비교.

방법: 각 지표를 학습 구간(2005~14) 분위수로 5등분 -> 같은 경계로 검증(2015~24)·참고(2025~) 평가.
'좋은 방향'은 학습 구간 결과로만 정하고, 검증·참고에서 같은 방향이 유지되는지 본다.
"""
import numpy as np
import pandas as pd

import bt_vcp as V
from bt_analyze import OUT

P = [("학습", "2005", "2015"), ("검증", "2015", "2025"), ("참고", "2025", "2100")]
FEATS = {
    "hi52p": "52주 고가 근접도 (George-Hwang)",
    "fip": "정보 불연속성 FIP (Da 등, 작을수록 꾸준한 상승)",
    "max21": "최근 한 달 최대 일간 상승 MAX (Bali 등)",
    "resid_mom": "잔차 모멘텀 (Blitz 등)",
    "rsl_p": "RS선 52주 고점 근접 (오닐·미너비니)",
    "r2_126": "6개월 추세 매끄러움 R² (Clenow)",
    "atrp": "변동성 ATR% (Qullamaggie ADR)",
    "vol_yr": "최근 50일 거래량 ÷ 1년 평균 (Lee-Swaminathan)",
    "ret21": "최근 1개월 수익 (단기 반전)",
    "vr5": "최근 5일 거래량 ÷ 50일 (채택한 필터)",
}


def main(m="US"):
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    x = t[(t["market"] == m)]
    x = x[V.current(x, m)].copy()
    per = {p: (x["entry_date"] >= a) & (x["entry_date"] < b) for p, a, b in P}
    rows = []
    for f, name in FEATS.items():
        if f not in x:
            continue
        q = x.loc[per["학습"], f].quantile([0.2, 0.4, 0.6, 0.8]).values
        b = np.digitize(x[f], q)          # 0..4
        r = {"지표": name}
        for p in per:
            g = x[per[p]].assign(b=b[per[p].values]).groupby("b")["R_E5"].mean()
            r[p] = " ".join(f"{g.get(k, np.nan):+.2f}" for k in range(5))
            y = x.loc[per[p], [f, "R_E5"]].dropna()
            r[f"{p}_상관"] = round(y[f].rank().corr(y["R_E5"].rank()), 3)
        # 학습에서 정한 방향으로 상위 60% 만 남기면
        top = b >= 2 if r["학습_상관"] > 0 else b <= 2
        for p in per:
            r[f"{p}_상위60%"] = round(x.loc[per[p].values & top, "R_E5"].mean() - x.loc[per[p], "R_E5"].mean(), 3)
        rows.append(r)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / f"bt_select_{m}.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(f"{m} 현재 규칙 거래", len(x), {p: round(x.loc[per[p], 'R_E5'].mean(), 2) for p in per})
    print("5분위 평균R (낮음 -> 높음)")
    print(o[["지표", "학습", "검증", "참고"]].to_string(index=False))
    print("\n순위상관 / 학습 방향으로 상위 60% 남겼을 때 평균R 변화")
    print(o[["지표", "학습_상관", "검증_상관", "참고_상관", "학습_상위60%", "검증_상위60%", "참고_상위60%"]].to_string(index=False))


if __name__ == "__main__":
    main()
