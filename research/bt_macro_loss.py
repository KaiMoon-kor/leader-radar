"""기업 특징 x 매크로: '적자 기업 x 금리 상승기' 신호가 나쁜가 (미국, 2009~).

- 신호: 현재 규칙(v4) 미국 신호, 참고로 v5(cz>=1.77)도. 청산 E5 (현재 규칙) -> R_E5
- 적자: 신호일에 공시돼 있던 최근 4분기 EPS 합 < 0 (SEC XBRL, 공시일 기준, 최초 공시값). EPS 없으면 영업이익 합.
- 금리 상승기: 신호일의 미국 5년물(^FVX)이 126거래일(약 6개월) 전보다 높음. 참고로 10년물(^TNX)도.
기간: 학습 2009~14 / 검증 2015~24 / 참고 2025~.
한계: 한국은 과거 재무 데이터(DART 키·KRX 로그인)가 로컬에 없어 제외. 상장폐지 종목 없음.
"""
import io
import pickle

import numpy as np
import pandas as pd
import requests

import bt_vcp as V
from bt_analyze import OUT
from bt_data import BT

PER = [("학습 09~14", "2009", "2015"), ("검증 15~24", "2015", "2025"), ("참고 25~", "2025", None), ("전체", "2009", None)]


def rate(sym):
    """야후 금리 지수 (^FVX 5년물, ^TNX 10년물). FRED 는 접속이 자주 막혀서 사용 안 함."""
    p = BT / f"rate_{sym.strip('^')}.pkl"
    try:
        import yfinance as yf
        s = yf.download(sym, start="2000-01-01", progress=False, auto_adjust=False)["Close"].squeeze().dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        s.to_pickle(p)
    except Exception:
        s = pd.read_pickle(p)
    return s


def ttm_at(q, day):
    """day 에 공개돼 있던 최근 4개 분기 합 (연속 분기, 최신 분기가 200일 이내)."""
    if q is None or len(q) == 0:
        return np.nan
    k = q[q["filed"] <= day].sort_values("end")
    if len(k) < 4:
        return np.nan
    last4 = k.iloc[-4:]
    if (day - last4["end"].iloc[-1]).days > 200 or (last4["end"].iloc[-1] - last4["end"].iloc[0]).days > 300:
        return np.nan
    return float(last4["val"].sum())


def stat(r):
    if len(r) < 15:
        return f"{len(r):>4}건  (표본 적음{'' if len(r) == 0 else f', 평균 {r.mean():+.2f}R'})"
    return f"{len(r):>4}건 평균 {r.mean():+.2f}R 승률 {(r > 0).mean():.0%} 중앙 {r.median():+.2f}R"


def main():
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t = t[t["market"] == "US"].copy()
    t["sig_date"] = pd.to_datetime(t["sig_date"])
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    x = t[V.current(t, "US") & (t["entry_date"] >= "2009")].copy()
    x["v5"] = (x["last_contr"] / (x["atrp"] * 100)) >= 1.77
    fin = pickle.loads((BT / "sec_fin.pkl").read_bytes())
    eps = [ttm_at(fin.get(s, {}).get("eps"), d) for s, d in zip(x["sym"], x["sig_date"])]
    op = [ttm_at(fin.get(s, {}).get("op"), d) for s, d in zip(x["sym"], x["sig_date"])]
    x["ttm"] = [e if not np.isnan(e) else o for e, o in zip(eps, op)]
    x["loss"] = np.where(np.isnan(x["ttm"]), np.nan, (x["ttm"] < 0).astype(float))

    for sid in ("^FVX", "^TNX"):
        s = rate(sid)
        chg = (s - s.shift(126)).reindex(x["sig_date"], method="ffill").values
        x[f"up_{sid}"] = np.where(np.isnan(chg), np.nan, (chg > 0).astype(float))

    print(f"미국 현재 규칙 신호 2009~: {len(x)}건, 흑/적자 판정 {x['loss'].notna().sum()}건 "
          f"(적자 {int(x['loss'].sum())}건 = {x['loss'].mean():.0%})")
    for sid, lab in (("^FVX", "5년물 6개월 상승"), ("^TNX", "10년물 6개월 상승")):
        print(f"\n================ 금리 기준: {lab} ================")
        for sub, msk in (("v4 전체", slice(None)), ("v5 (cz>=1.77)", x["v5"])):
            y = x[msk]
            print(f"--- {sub}")
            for ln, lv in (("흑자", 0.0), ("적자", 1.0)):
                for rn, rv in (("금리 하락·안정", 0.0), ("금리 상승", 1.0)):
                    z = y[(y["loss"] == lv) & (y[f"up_{sid}"] == rv)]
                    print(f"  {ln} x {rn}")
                    for p, a, b in PER:
                        w = z[(z["entry_date"] >= a) & (z["entry_date"] < (b or "2999"))]
                        print(f"      {p}: {stat(w['R_E5'])}")
    x.to_pickle(OUT / "bt_macro_loss.pkl")


if __name__ == "__main__":
    main()
