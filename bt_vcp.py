"""정석 VCP(수축이 매번 줄어듦) vs 현재 규칙(v4) + 후보 축약용 필터 하나씩 비교.

입력: bt2.py 결과(bt2_trades_KR_US.pkl, 베이스 세부값 포함). 청산은 실전과 같은 E5(거래량 실린 50일선 이탈).
현재 규칙: 등급 A/B, RS 80+, 피벗 -3% 이내, 손익비 3+ (미국 목표 캡 없음, 한국 캡), 미국 S&P 200일선 위, 한국 마지막 수축 8% 이하.
"""
import datetime as dt

import numpy as np
import pandas as pd

from bt_analyze import OUT
from bt2_analyze import PERIODS, st

ROOT = OUT.parent


def strict(c, lim=10.0, nmin=2):
    """정석 VCP: 수축 2개 이상, 매번 이전보다 작음(허용 오차 없음), 마지막 수축 lim% 이하."""
    c = list(c)
    return len(c) >= nmin and all(b < a for a, b in zip(c, c[1:])) and c[-1] <= lim


def current(x, m):
    base = (x["grade"] != "C") & (x["rs"] >= 80) & (x["dist"] >= -0.03)
    if m == "US":
        return base & (x["rr_unc"] >= 3) & (x["regime"] == 1)
    return base & (x["rr_cap"] >= 3) & (x["last_contr"] <= 8)


def variants(x, m):
    cur = current(x, m)
    sv = x["contr"].map(strict)
    return {
        "현재 규칙(v4)": cur,
        "정석 VCP만 (손익비 필터 대신)": sv & (x["rs"] >= 80) & (x["dist"] >= -0.03)
        & ((x["regime"] == 1) if m == "US" else (x["last_contr"] <= 8)),
        "현재 + 정석 VCP": cur & sv,
        "현재 + 정석 VCP + 거래량 마름(<1.0)": cur & sv & (x["dry_up"] < 1.0),
        "현재 + 등급 A만 (지금 VCP 판정)": cur & x["is_vcp"],
        "현재 + 수축 3번 이상·매번 감소": cur & x["contr"].map(lambda c: strict(c, 10, 3)),
        # 큰 파동(지그재그 문턱 2배) 기준: 줄어들다 커지는 패턴 제외
        **({"현재 + 큰 파동 매번 줄어듦": cur & x["contr2"].map(lambda c: strict(c, 100)),
            "현재 + 큰 파동 커지는 것 제외(1개 포함)": cur & x["contr2"].map(
                lambda c: len(c) <= 1 or all(b <= a * 1.15 for a, b in zip(c, c[1:])))} if "contr2" in x else {}),
        "현재 + 거래량 마름 <0.8":cur & (x["dry_up"] < 0.8),
        "현재 + 마지막 수축 ≤6%": cur & (x["last_contr"] <= 6),
        "현재 + 베이스 25일 이상": cur & (x["base_len"] >= 25),
        "현재 + 베이스 깊이 ≤25%": cur & (x["depth"] <= 0.25),
        "현재 + RS 90 이상": cur & (x["rs"] >= 90),
        "현재 + 손익비 5 이상": cur & ((x["rr_unc"] if m == "US" else x["rr_cap"]) >= 5),
        "(참고·사후) 현재 + 진입일 거래량 1.5배": cur & (x["bo_vol"] >= 1.5),
    }


def today_counts():
    """오늘 후보 CSV에 같은 필터를 걸면 '매수 검토 대상'이 몇 개로 주는지."""
    out = {}
    for m in ("us", "kr"):
        fs = sorted((ROOT).glob(f"*_{m}_candidates.csv"))
        if not fs:
            continue
        d = pd.read_csv(fs[-1])
        if d.empty:
            continue
        d["contr"] = d["contractions"].map(lambda s: tuple(float(v) for v in s.strip("[]").split(",") if v.strip()))
        d["last_contr"] = d["contr"].map(lambda c: c[-1] if c else np.nan)
        d["dist"] = d["close"] / d["pivot"] - 1
        d["regime"] = 1
        d["rr_unc"] = d["rr_cap"] = d["rr"]
        d["depth"] = d["base_depth"]
        d["bo_vol"] = d["breakout_vol"]
        # 실전은 돌파·연장 종목도 보여주므로 피벗 거리 조건은 빼고 센다
        d["dist"] = d["dist"].clip(lower=-0.03)
        out[m.upper()] = (fs[-1].name[:10], {k: int(v.sum()) for k, v in variants(d, m.upper()).items()}, len(d))
    return out


def main():
    t = pd.read_pickle(OUT / "bt2_trades_KR_US.pkl")
    t["entry_date"] = pd.to_datetime(t["entry_date"])
    tc = today_counts()
    rows = []
    for m in ("US", "KR"):
        x0 = t[t["market"] == m]
        for name, msk in variants(x0, m).items():
            r = {"market": m, "variant": name}
            for pname, a, b in PERIODS:
                per = (x0["entry_date"] >= a) & (x0["entry_date"] < b)
                yrs = (min(pd.Timestamp(b), x0["entry_date"].max()) - pd.Timestamp(a)).days / 365.25
                s = st(x0[msk & per], "R_E5", yrs)
                p = pname.split()[0]
                r.update({f"{p}_n": s["n"], f"{p}_win": s.get("win"), f"{p}_avgR": s.get("avgR"),
                          f"{p}_PF": s.get("PF"), f"{p}_R/년": s.get("R/년")})
            if m in tc:
                r["오늘"] = tc[m][1].get(name)
            rows.append(r)
    o = pd.DataFrame(rows)
    o.to_csv(OUT / "bt_vcp.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(o.to_string(index=False))
    for m, (day, _, n) in tc.items():
        print(m, "오늘 후보 파일", day, "전체", n)


if __name__ == "__main__":
    main()
