"""레이더 기본 컨셉 점검. python research/concept_check.py
매월 말, 거래대금 하한 통과 종목 전체를 묶음으로 나눠 다음 1·3·6개월을 비교 (한국 상폐 포함, 미국은 현재 상장 종목 -> 묶음끼리 비교 위주).
 전제 1 강한 종목은 계속 강하다      : 주도주(추세+RS80) vs 전체 평균 vs 지수
 전제 2 강한 업종의 강한 종목이 더 낫다: 업종도 6개월 상위 20%
 전제 3 큰손이 사는 큰 종목이 더 낫다  : 거래대금 상위 10%
 전제 4 크게 오르는 종목은 주도주에서 나온다: 다음 6개월 +50% 이상 / -30% 이하가 될 확률
미리 정한 기간: 1995~2009, 2010~17, 2018~26. 수익은 +400% 에서 자름(자료 오류 방지).
"""
import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import scenario as SC
from bt2 import MIN_VAL

P = [("1995~09", "1995", "2009"), ("2010~17", "2010", "2017"), ("2018~26", "2018", "2026")]


def main():
    pd.set_option("display.width", 250)
    for m in ("US", "KR"):
        px = B3.us_full() if m == "US" else B3.kr_full()
        C = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32").loc["1993":]
        V = pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float32").loc["1993":]
        dv = (C * V).rolling(20, min_periods=15).mean()
        med = dv.median(axis=1).rolling(250, min_periods=20).mean()
        ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
        s50, s150, s200 = (C.rolling(n).mean() for n in (50, 150, 200))
        tt = (C > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(22)) & (C >= C.rolling(252).min() * 1.3) & (C >= C.rolling(252).max() * 0.75)
        rs = (0.4 * (C / C.shift(63) - 1) + 0.2 * (C / C.shift(126) - 1) + 0.2 * (C / C.shift(189) - 1) + 0.2 * (C / C.shift(252) - 1)).where(ok).rank(axis=1, pct=True) * 100
        F = C.ffill()                                     # 상폐되면 마지막 가격(정리매매)으로 고정
        me = C.index.to_series().groupby(C.index.to_period("M")).max().values
        me = pd.DatetimeIndex(me)
        ic = bt3._index_close(m).reindex(C.index).ffill()
        sec = pd.Series(SC.sectors(m) if hasattr(SC, "sectors") else __import__("priority").sectors(m))
        r6 = (C / C.shift(126) - 1).reindex(me).where(ok.reindex(me)).clip(upper=4)
        cols = [c for c in C.columns if c in sec.index]
        g = r6[cols].T.groupby(sec[cols]).agg(["mean", "count"]) if False else None
        sm = pd.DataFrame({n: r6[list(ix)].mean(axis=1).where(r6[list(ix)].notna().sum(axis=1) >= 5) for n, ix in sec[cols].groupby(sec[cols]).groups.items()}).rank(axis=1, pct=True)
        hot = pd.DataFrame({c: sm[sec[c]] >= 0.8 for c in cols}).reindex(columns=C.columns, fill_value=False)
        okm, rsm, ttm = ok.reindex(me), rs.reindex(me), tt.reindex(me)
        big = dv.reindex(me).where(okm).rank(axis=1, pct=True) >= 0.9
        lead = okm & ttm & (rsm >= 80)
        G = {"전체 (거래대금 통과)": okm & rsm.notna(), "주도주 (추세+RS80)": lead, "  RS95+": lead & (rsm >= 95), "  업종도 강함": lead & hot, "  거래대금 상위 10%": lead & big,
             "  업종 강함 & 큰 종목": lead & hot & big, "약한 종목 (RS 20 이하)": okm & (rsm <= 20), "큰 종목 전체": okm & big & rsm.notna()}
        pos = C.index.get_indexer(me)
        rows = []
        for h, hn in ((21, "1개월"), (126, "6개월")):
            fut = pd.DataFrame(index=me, columns=C.columns, dtype="float32")
            for k, i in enumerate(pos):
                if i + h < len(C):
                    fut.iloc[k] = (F.iloc[i + h].values / C.iloc[i].values - 1).clip(max=4)
            ixf = pd.Series([ic.iloc[i + h] / ic.iloc[i] - 1 if i + h < len(C) else np.nan for i in pos], index=me)
            allm = fut.where(G["전체 (거래대금 통과)"]).mean(axis=1)
            for nm, q in G.items():
                x = fut.where(q)
                a = x.mean(axis=1)
                r = {"보유": hn, "묶음": nm, "월평균 종목": int(q.loc["1995":].sum(axis=1).median())}
                for pn, lo, hi in P:
                    d1, d2 = (a - allm).loc[lo:hi].dropna(), (a - ixf).loc[lo:hi].dropna()
                    lag = h // 21
                    def t(d):
                        e = d - d.mean()
                        v = (e @ e) / len(d) + 2 * sum((1 - j / lag) * (e.values[j:] @ e.values[:-j]) / len(d) for j in range(1, lag))
                        return d.mean() / np.sqrt(v / len(d))
                    r[pn] = f"평균대비 {d1.mean() * 100:+.1f}% (t{t(d1):+.1f}) / 지수대비 {d2.mean() * 100:+.1f}% (t{t(d2):+.1f})" if nm[:2] != "전체" else f"지수대비 {d2.mean() * 100:+.1f}% (t{t(d2):+.1f})"
                if h == 126:
                    v = x.loc["2010":].values.ravel()
                    v = v[np.isfinite(v)]
                    r["2010~ +50%↑ / -30%↓ / 중앙"] = f"{(v >= 0.5).mean() * 100:.1f}% / {(v <= -0.3).mean() * 100:.1f}% / {np.median(v) * 100:+.1f}%"
                rows.append(r)
            if h == 126:
                w = fut.loc["2010":]
                A = G["전체 (거래대금 통과)"].loc["2010":]
                win = (w >= w.where(A).quantile(0.98, axis=1).values[:, None]) & A
                print(f"\n{m}: 다음 6개월 상위 2% 급등주 중 시작 때 주도주였던 비율 {(win & lead.loc['2010':]).sum().sum() / win.sum().sum() * 100:.0f}% (전체에서 주도주 비중 {(lead.loc['2010':]).sum().sum() / A.sum().sum() * 100:.0f}%)")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
