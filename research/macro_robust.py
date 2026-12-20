"""'고물가 상승' 국면 견고성: 문턱 바꾸기, 사건 하나씩 빼기, 현재 상태. python macro_robust.py"""
import numpy as np
import pandas as pd

import bt3
import macro_data as M

pd.set_option("display.width", 250)


def run(m, w, r, cash, periods):
    dr = w * r + (1 - w) * cash
    eq = (1 + dr).cumprod()
    out = []
    for lo, hi in periods:
        mm = bt3.metrics(eq.loc[lo:hi])
        out.append(f"{mm['연수익%']:.1f}/{mm['MDD%']:.0f}/{mm['샤프']:.2f}")
    return out


def main():
    f = M.macro_daily()
    mc = M.collect()
    cpi = mc["cpi"]
    for m in ("US", "KR"):
        c = bt3._index_close(m).astype(float)
        cal = c.index
        r = c.pct_change().fillna(0)
        cash = (mc["yahoo"]["^IRX"].reindex(cal).ffill() / 100 / 252).fillna(0) if m == "US" else pd.Series(0.0, index=cal)
        above = (c > c.rolling(200).mean()).shift(1).fillna(True).astype(float)
        periods = ([("1975", "1994"), ("1995", "2009"), ("2010", "2026")] if m == "US"
                   else [("1991", "2004"), ("2005", "2014"), ("2015", "2026")])
        rows = [{"규칙": "지수 보유", **dict(zip([a for a, _ in periods], run(m, pd.Series(1.0, index=cal), r, cash, periods)))},
                {"규칙": "200일선", **dict(zip([a for a, _ in periods], run(m, above, r, cash, periods)))}]
        for lvl in (0.03, 0.04, 0.05):
            for k in (3, 6, 12):
                cy = cpi / cpi.shift(12) - 1
                bad = (cy > lvl) & (cy - cy.shift(k) > 0)
                b = M._monthly_to_daily(bad.astype(float), 10, cal).shift(1).fillna(0)
                w = 1 - b
                rows.append({"규칙": f"CPI>{lvl:.0%} & {k}개월 전보다 높음 → 현금", "현금 비중%": round(b.mean() * 100),
                             **dict(zip([a for a, _ in periods], run(m, w, r, cash, periods)))})
                if lvl == 0.04 and k == 6:
                    rows.append({"규칙": "  └ 200일선과 함께", **dict(zip([a for a, _ in periods], run(m, above * w, r, cash, periods)))})
        print(f"\n### {'S&P500' if m == 'US' else '코스피'}  칸 = 연수익%/MDD%/샤프 (구간 시작 연도)")
        print(pd.DataFrame(rows).to_string(index=False))
        # 사건 하나씩 빼기 (기본 정의 4%/6개월): 그 사건 기간은 둘 다 지수 보유로 바꿔서 비교
        cy = cpi / cpi.shift(12) - 1
        bad = M._monthly_to_daily(((cy > 0.04) & (cy - cy.shift(6) > 0)).astype(float), 10, cal).shift(1).fillna(0)
        eps = {"1970s": ("1973", "1982"), "1987~91": ("1987", "1991"), "2005~08": ("2005", "2008"), "2021~22": ("2021", "2022"),
               "2026": ("2026", "2026")}
        print("사건별 기여 (고물가 규칙 − 지수 보유, 그 기간 누적수익 %p):")
        for nm, (lo, hi) in eps.items():
            x = r.loc[lo:hi]
            if len(x) == 0:
                continue
            w = 1 - bad.loc[lo:hi]
            a = (1 + w * x + (1 - w) * cash.loc[lo:hi]).prod() - 1
            h = (1 + x).prod() - 1
            print(f"  {nm:8s} 현금 비중 {bad.loc[lo:hi].mean() * 100:4.0f}%  규칙 {a * 100:+6.1f}%  보유 {h * 100:+6.1f}%  차이 {(a - h) * 100:+6.1f}%p")
    last = f.dropna(subset=["cpi_yoy"]).iloc[-1]
    print("\n현재(마지막 사용 가능 값):", f.index[-1].date(), "CPI YoY", round(last["cpi_yoy"] * 100, 2),
          "6개월 변화", round(last["cpi_yoy_chg6"] * 100, 2), "Sahm", round(last["sahm"], 2),
          "커브", round(last["curve"], 2), "NFCI", last["nfci"])
    print("CPI 최근 6개월 YoY:", ((cpi / cpi.shift(12) - 1) * 100).round(2).tail(8).to_dict())


if __name__ == "__main__":
    main()
