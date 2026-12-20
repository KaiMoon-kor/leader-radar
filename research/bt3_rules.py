"""v5 규칙 요소별 장기 재검증 (bt3 거래 기록 사용). python bt3_rules.py [KR|US]

각 필터를 하나씩 넣고/빼서 구간별 거래당 평균 R, t값, 합계 R, 그리고 1% 리스크 계좌 연수익·MDD 를 본다.
채택 기준(기존 CHANGELOG 와 같음): 여러 구간에서 같은 방향으로 나아져야 함. 한 구간만 좋은 건 우연 취급.
"""
import sys

import numpy as np
import pandas as pd

import bt3
from bt_analyze import OUT

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 40)


def load(m):
    import bt3_data as B3
    t = pd.read_pickle(OUT / f"bt3_trades_{m}.pkl")
    for c in ("entry_date", "exit_date", "sig_date"):
        t[c] = pd.to_datetime(t[c])
    t["cz"] = t["last_contr"] / (t["atrp"] * 100)
    t["base"] = (t["grade"] != "C") & (t["rs"] >= 80) & (t["dist"] >= -0.03)
    ix = B3.indices()
    if m == "KR":
        meta = B3.kr_meta()
        t["mkt2"] = t["sym"].map(meta["market"])
        t["delisted"] = t["sym"].map(meta["delisted"]).notna()
        t["spac"] = t["sym"].map(meta["spac"]).fillna(False)
        kq = ix["KOSDAQ"]["Close"]
        t["kq_up"] = (kq > kq.rolling(200).mean()).reindex(t["sig_date"], method="ffill").values
        ks = ix["KOSPI"]["Close"]
        t["ks_up50"] = (ks > ks.rolling(50).mean()).reindex(t["sig_date"], method="ffill").values
    else:
        sp = ix["GSPC"]["Close"]
        t["sp_up50"] = (sp > sp.rolling(50).mean()).reindex(t["sig_date"], method="ffill").values
    return t.sort_values(["entry_date", "rs"], ascending=[True, False])


def row(name, s, m, prices, ic, port=True):
    out = {"규칙": name}
    for pn, lo, hi in bt3.PERIODS[m]:
        x = s[(s["entry_date"] >= lo) & (s["entry_date"] <= f"{hi}-12-31")]["R_E5"]
        if pn.startswith("전체"):
            se = x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan
            out["전체 건수"] = len(x)
            out["전체 평균R"] = round(x.mean(), 2) if len(x) else np.nan
            out["t값"] = round(x.mean() / se, 1) if se and se > 0 else np.nan
            out["합계R"] = round(x.sum())
        else:
            out[pn] = f"{x.mean():+.2f} ({len(x)})" if len(x) else "-"
    if port and len(s) > 5:
        lo = bt3.PERIODS[m][-1][1]
        eq = bt3.portfolio(m, s[s["entry_date"] >= lo], prices, ic)
        mm = bt3.metrics(eq.loc[lo:])
        out["계좌 연%"], out["MDD%"] = mm["연수익%"], mm["MDD%"]
    return out


def show(title, rows):
    print(f"\n### {title}")
    print("구간 칸 = 거래당 평균R (건수)")
    print(pd.DataFrame(rows).to_string(index=False))


def kr(t, prices, ic):
    b = t[t["base"] & ~t["spac"]]
    rr3c, rr3u, lc8 = b["rr_cap"] >= 3, b["rr_unc"] >= 3, b["last_contr"] <= 8
    v5 = b[rr3c & lc8]
    show("한국 ① 현재 v5 와 필터 하나씩 빼기", [
        row("v5 (손익비캡≥3 + 수축≤8%)", v5, "KR", prices, ic),
        row("손익비 필터 뺌 (수축≤8%만)", b[lc8], "KR", prices, ic),
        row("수축 필터 뺌 (손익비캡≥3만)", b[rr3c], "KR", prices, ic),
        row("둘 다 뺌 (기본 셋업 전체)", b, "KR", prices, ic),
    ])
    show("한국 ② 손익비 정의·문턱", [
        row("손익비캡≥2 + 수축≤8%", b[(b["rr_cap"] >= 2) & lc8], "KR", prices, ic),
        row("손익비(캡 없음)≥3 + 수축≤8%", b[rr3u & lc8], "KR", prices, ic),
        row("손익비(캡 없음)≥3", b[rr3u], "KR", prices, ic),
        row("손익비(캡 없음)≥5", b[b["rr_unc"] >= 5], "KR", prices, ic),
    ])
    show("한국 ③ 미국식 필터 적용 (캡 없음 손익비≥3 기준)", [
        row("+ cz≥1.77", b[rr3u & (b["cz"] >= 1.77)], "KR", prices, ic),
        row("+ 코스피 200일선 위", b[rr3u & (b["regime"] == 1)], "KR", prices, ic),
        row("+ 코스닥 200일선 위", b[rr3u & (b["kq_up"] == 1)], "KR", prices, ic),
        row("+ 코스피 50일선 위", b[rr3u & (b["ks_up50"] == 1)], "KR", prices, ic),
        row("+ cz≥1.77 + 코스피 200일선 위", b[rr3u & (b["cz"] >= 1.77) & (b["regime"] == 1)], "KR", prices, ic),
    ])
    show("한국 ④ 시장·종목 구분 (기본 셋업 전체)", [
        row("코스피 종목", b[b["mkt2"] == "KOSPI"], "KR", prices, ic, port=False),
        row("코스닥 종목", b[b["mkt2"] == "KOSDAQ"], "KR", prices, ic, port=False),
        row("우선주 제외", b[b["sym"].str[-1] == "0"], "KR", prices, ic, port=False),
        row("RS 90 이상", b[b["rs"] >= 90], "KR", prices, ic, port=False),
        row("돌파 거래량 1.5배 이상", b[b["bo_vol"] >= 1.5], "KR", prices, ic, port=False),
        row("손절폭 8% 이하", b[b["stop_pct"] <= 0.08], "KR", prices, ic, port=False),
    ])
    show("한국 ⑤ 청산 방식 (기본 셋업 전체, E1=종가 50일선 이탈)", [
        {**row("E5 거래량 실린 50일선 (현재)", b, "KR", prices, ic, port=False)},
        {**row("E1 종가 50일선", b.assign(R_E5=b["R_E1"]), "KR", prices, ic, port=False)},
    ])
    d = b[b["entry_date"] >= "2005"]
    print("\n### 한국 ⑥ 상장폐지 종목 영향 (2005~ 기본 셋업)")
    for nm, s in [("전체", d), ("상폐 종목만", d[d["delisted"]]), ("상폐 제외 (기존 데이터와 같음)", d[~d["delisted"]])]:
        print(f"{nm:28s} 건수 {len(s):5d}  평균R {s['R_E5'].mean():+.2f}  승률 {(s['R_E5'] > 0).mean() * 100:.0f}%")
    print("\n### 한국 ⑦ v5 큰 수익 거래 (데이터 오류 점검)")
    print(v5.nlargest(6, "R_E5")[["sym", "entry_date", "exit_date", "entry_px", "exit_px", "stop", "R_E5"]].to_string(index=False))


def us(t, prices, ic):
    b = t[t["base"]]
    rr, rg, cz = b["rr_unc"] >= 3, b["regime"] == 1, b["cz"] >= 1.77
    show("미국 ① v5 와 필터 하나씩 빼기", [
        row("v5 (손익비≥3 + 200일선 + cz)", b[rr & rg & cz], "US", prices, ic),
        row("손익비 필터 뺌", b[rg & cz], "US", prices, ic),
        row("200일선 필터 뺌", b[rr & cz], "US", prices, ic),
        row("cz 필터 뺌 (= v4)", b[rr & rg], "US", prices, ic),
        row("기본 셋업 전체", b, "US", prices, ic),
    ])
    show("미국 ② 문턱 바꿔보기 (나머지 v5 그대로)", [
        row("손익비≥2", b[(b["rr_unc"] >= 2) & rg & cz], "US", prices, ic),
        row("손익비≥5", b[(b["rr_unc"] >= 5) & rg & cz], "US", prices, ic),
        row("cz≥1.0", b[rr & rg & (b["cz"] >= 1.0)], "US", prices, ic),
        row("cz≥2.5", b[rr & rg & (b["cz"] >= 2.5)], "US", prices, ic),
        row("200일선 대신 50일선", b[rr & cz & (b["sp_up50"] == 1)], "US", prices, ic),
        row("200일선 또는 50일선 위", b[rr & cz & ((b["sp_up50"] == 1) | rg)], "US", prices, ic),
    ])
    v5 = b[rr & rg & cz]
    show("미국 ③ 청산 방식 (v5 거래)", [
        row("E5 거래량 실린 50일선 (현재)", v5, "US", prices, ic, port=False),
        row("E1 종가 50일선", v5.assign(R_E5=v5["R_E1"]), "US", prices, ic, port=False),
    ])


if __name__ == "__main__":
    import bt3_data as B3
    for m in sys.argv[1:] or ["KR", "US"]:
        t = load(m)
        prices = B3.kr_full() if m == "KR" else B3.us_full()
        ic = bt3._index_close(m)
        (kr if m == "KR" else us)(t, prices, ic)
