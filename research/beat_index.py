"""지수를 이기는 방법이 지금 자료 안에 있는가 (2026-12-24 사용자 질문). python research/beat_index.py

결과 전에 고정. 원리가 다른 방법만, 설정은 교과서 기본값 하나씩 (바꿔 가며 고르지 않음). 기간은 reval 과 같음: 검증 2010~17, 시험 2018~26.
 A 미국 SPY 200일선 위에서만 (아래면 3개월 국채)
 B 미국 S&P500 2배, 200일선 위에서만 (이자·보수 반영, 아래면 국채)
 C 미국 업종 ETF 9개 중 12-1개월 모멘텀 상위 3개 (매월, 생존 편향 없음)
 D 미국 모멘텀 ETF(MTUM) / E 저변동 ETF(USMV) / F 우량 ETF(QUAL): 실제 상품 (2011~13년 상장 이후)
 G 한국 거래대금 상위 300종목(상폐 포함) 중 12-1 모멘텀 상위 30, 매월 동일가중
 H 한국 같은 300종목 중 1년 변동성 최저 30
 I 한국 모멘텀 상위 절반 중 변동성 최저 30
 J 미국 거래대금 상위 500 중 G/H/I 와 같은 방법 -> 현재 상장 종목뿐이라 '같은 500종목 동일가중' 과 비교 (편향 상쇄)
 K 분산: SPY 60% + 미국 중기채 40% / 미국·한국 지수 반반 (원화)
 L 지금 레이더의 지수 배분 세 칸 (원화) vs 같은 세 지수 1/3씩 그냥 보유   ※ 규칙을 2005~26년 전체를 보고 골랐으므로 '시험'이 아님
합격: 검증·시험 모두 연수익과 샤프가 비교 지수보다 높고, 합친 월 초과수익 t >= 2
비용: 한국 편도 0.25%, 미국 주식 0.1%, ETF 0.05%. 신호는 전날 종가, 매매는 매월 첫 거래일 종가.
"""
import contextlib
import io

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3

P = [("~2009", "2000-01-01", "2009-12-31"), ("검증 10~17", "2010-01-01", "2017-12-31"), ("시험 18~26", "2018-01-01", "2026-12-31")]


def met(r):
    r = r.dropna()
    if len(r) < 250:
        return None
    e = (1 + r).cumprod()
    y = len(r) / 252
    return e.iloc[-1] ** (1 / y) - 1, (e / e.cummax()).min() - 1, r.mean() * 252 / (r.std() * np.sqrt(252))


def row(nm, r, b):
    d = pd.concat([r.rename("r"), b.rename("b")], axis=1).dropna()
    o, win = {"방법": nm}, []
    for pn, lo, hi in P:
        x = d.loc[lo:hi]
        a, c = met(x["r"]), met(x["b"])
        if a is None:
            o[pn] = "-"
            continue
        o[pn] = f"{a[0] * 100:.1f}%({a[1] * 100:.0f}) {a[2]:.2f} vs {c[0] * 100:.1f}%({c[1] * 100:.0f}) {c[2]:.2f}"
        if pn != "~2009":
            win.append((a[0] > c[0], a[2] > c[2]))
    m = (1 + d.loc["2010":]).resample("ME").prod() - 1
    e = m["r"] - m["b"]
    t = e.mean() / (e.std() / np.sqrt(len(e)))
    o["2010~ 초과/년"] = f"{e.mean() * 1200:+.1f}%p t{t:+.1f}"
    o["수익"] = "O" if len(win) == 2 and all(w[0] for w in win) else "X"
    o["샤프"] = "O" if len(win) == 2 and all(w[1] for w in win) else "X"
    o["합격"] = "합격" if o["수익"] == o["샤프"] == "O" and t >= 2 else "-"
    return o


def monthly(close, pick, cost):
    """pick(전날까지 close 행 위치) -> 종목 목록. 매월 첫 거래일 종가에 교체, 동일가중(월중 비중 변화 허용)."""
    cal = close.index
    first = np.flatnonzero(~cal.to_period("M").duplicated())
    ff = close.ffill()
    out, old = pd.Series(0.0, index=cal), {}
    for a, b in zip(first, list(first[1:]) + [len(cal) - 1]):
        if a < 260:
            continue
        s = [x for x in pick(a - 1) if np.isfinite(ff[x].iloc[a])]
        if not s:
            old = {}
            continue
        w = ff[s].iloc[a:b + 1] / ff[s].iloc[a]
        e = w.mean(axis=1)
        out.iloc[a + 1:b + 1] = (e / e.shift(1) - 1).values[1:]
        new = {x: 1 / len(s) for x in s}
        turn = sum(abs(new.get(x, 0) - old.get(x, 0)) for x in set(new) | set(old))
        out.iloc[min(a + 1, len(cal) - 1)] -= turn * cost
        v = w.iloc[-1] / len(s)
        old = (v / v.sum()).to_dict()
    out.iloc[:first[first >= 260][0] + 1] = np.nan
    return out


def stocks(m, top):
    px = B3.us_full() if m == "US" else B3.kr_full()
    C = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float64").loc["1998":]
    V = pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float64").loc["1998":]
    dv = (C * V).rolling(20, min_periods=15).mean()
    lr = np.log(C / C.shift(1)).clip(-0.4, 0.4)
    vol = lr.rolling(250, min_periods=200).std()
    mom = C.shift(21) / C.shift(252) - 1

    def uni(i):
        x = dv.iloc[i].where(C.iloc[i].notna() & mom.iloc[i].notna() & vol.iloc[i].notna()).dropna()
        return x.nlargest(top).index

    cost = 0.0025 if m == "KR" else 0.001
    return {"모멘텀 상위 30": monthly(C, lambda i: mom.iloc[i][uni(i)].nlargest(30).index, cost),
            "저변동 30": monthly(C, lambda i: vol.iloc[i][uni(i)].nsmallest(30).index, cost),
            "모멘텀 절반 중 저변동 30": monthly(C, lambda i: vol.iloc[i][mom.iloc[i][uni(i)].nlargest(top // 2).index].nsmallest(30).index, cost),
            "전체 동일가중": monthly(C, uni, cost)}


def main():
    import yfinance as yf
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)
    S9 = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    y = yf.download(S9 + ["SPY", "MTUM", "USMV", "QUAL", "IEF", "069500.KS", "KRW=X"], start="1998-01-01", auto_adjust=True, progress=False)["Close"]
    irx = yf.download("^IRX", start="1998-01-01", progress=False, multi_level_index=False)["Close"]
    us = y["SPY"].dropna()
    cal = us.index
    b = us.pct_change()
    rf = (irx.reindex(cal).ffill() / 100 / 252).fillna(0)
    ab = (us > us.rolling(200).mean()).shift(1).fillna(False).astype(bool)
    sw = ab.astype(int).diff().abs().fillna(0)
    rows = [row("A SPY 200일선 위에서만", (b.where(ab, rf) - sw * 0.0005).iloc[200:], b),
            row("B S&P500 2배, 200일선 위에서만", ((2 * b - rf - 0.0095 / 252).where(ab, rf) - sw * 0.001).iloc[200:], b),
            row("B' (참고) S&P500 2배 항상", (2 * b - rf - 0.0095 / 252).iloc[200:], b)]
    x = y[S9].reindex(cal)
    mom = x.shift(21) / x.shift(252) - 1
    rows.append(row("C 업종 ETF 모멘텀 상위 3", monthly(x, lambda i: mom.iloc[i].dropna().nlargest(3).index, 0.0005), b))
    for k, n in (("MTUM", "D 모멘텀 ETF"), ("USMV", "E 저변동 ETF"), ("QUAL", "F 우량 ETF")):
        r = y[k].dropna().pct_change()
        rows.append(row(f"{n} {k} ({r.index[0]:%Y}~)", r, b))
    ief = y["IEF"].reindex(cal).pct_change()
    rows.append(row("K1 SPY 60 + 중기채 40", 0.6 * b + 0.4 * ief, b))
    ks = bt3._index_close("KR")
    import reval as V
    kr = V.index_tr("KR").pct_change().loc["1999":]
    fx = y["KRW=X"].dropna().pct_change()
    both = pd.concat([b, fx, kr], axis=1, keys=["u", "f", "k"])
    both = both.loc[both["u"].notna() | both["k"].notna()].fillna(0).loc["2004":]
    rows.append(row("K2 미국·한국 지수 반반 (vs 한국)", 0.5 * ((1 + both["u"]) * (1 + both["f"]) - 1) + 0.5 * both["k"], both["k"]))
    rows.append(row("K2 미국·한국 지수 반반 (vs 미국 원화)", 0.5 * ((1 + both["u"]) * (1 + both["f"]) - 1) + 0.5 * both["k"], (1 + both["u"]) * (1 + both["f"]) - 1))
    kq = stocks("KR", 300)
    for n, r in kq.items():
        rows.append(row(f"G~I 한국 {n} (vs 코스피)", r, kr))
    uq = stocks("US", 500)
    for n in list(uq)[:3]:
        rows.append(row(f"J 미국 {n} (vs 같은 500 동일가중)", uq[n], uq["전체 동일가중"]))
    with contextlib.redirect_stdout(io.StringIO()):
        import bt_mkt_alloc as MA
    R = MA.R.mean(axis=1)
    hold = pd.DataFrame({k: MA.S[k]["on"] for k in ("US",)})      # 자리 표시
    kq_ix = B3.indices()["KOSDAQ"]["Close"].astype(float).pct_change()
    ks_r = ks.pct_change() + 0.015 / 252
    h = pd.concat([((1 + b) * (1 + fx.reindex(b.index).fillna(0)) - 1), ks_r, kq_ix], axis=1).reindex(R.index).fillna(0).mean(axis=1)
    rows.append(row("L 지금 레이더 지수 배분 (vs 세 지수 그냥 보유)", R, h))
    yr = R.index.year
    rows.append(row("L 〃 (vs 미국 지수 원화)", R, ((1 + b) * (1 + fx.reindex(b.index).fillna(0)) - 1).reindex(R.index).fillna(0)))
    print("칸 = 방법 연수익(최대낙폭) 샤프 vs 비교 지수. 세금 전")
    print(pd.DataFrame(rows).to_string(index=False))
    z = pd.concat([R.rename("rule"), h.rename("hold")], axis=1)
    print("\nL 연도별 (규칙/보유 %):", {int(k): f"{((1 + v['rule']).prod() - 1) * 100:.0f}/{((1 + v['hold']).prod() - 1) * 100:.0f}" for k, v in z.groupby(yr)})


if __name__ == "__main__":
    main()
