"""'강한 업종의 큰 주도주'(미국) 단서 점검. python research/big_leader.py
concept_check.py 를 보고 떠올린 가설이므로 같은 자료에서의 결과는 '발견'이지 '검증'이 아니다. 그래서 다음만 본다.
 1) 계좌: 매월 첫 거래일 교체, 동일가중, 비용 편도 0.1%, SPY(배당 포함)와 비교. 종목이 3개 미만인 달은 남는 몫을 SPY
 2) 기준을 바꿔도 비슷한가 (업종 상위 10/20/30%, 거래대금 상위 5/10/20%, RS 70/80/90) - 가장 좋은 것을 고르지 않고 전체 분포를 봄
 3) 생존 편향: 같은 자료의 '큰 종목 전체', '큰 주도주(업종 무관)' 와 비교. 매년 종목의 2%/4% 가 -80% 로 사라졌다고 가정하면
 4) 상위 기여 종목 5개를 빼면, 연도별
"""
import numpy as np
import pandas as pd

import bt3_data as B3
import priority as PR
import reval as V
from beat_index import met
from bt2 import MIN_VAL


def main():
    pd.set_option("display.width", 220)
    px = B3.us_full()
    C = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32").loc["1993":]
    O = pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float32").loc["1993":]
    dv = (C * O).rolling(20, min_periods=15).mean()
    med = dv.median(axis=1).rolling(250, min_periods=20).mean()
    ok = dv.ge(MIN_VAL["US"] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
    s50, s150, s200 = (C.rolling(n).mean() for n in (50, 150, 200))
    tt = (C > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(22)) & (C >= C.rolling(252).min() * 1.3) & (C >= C.rolling(252).max() * 0.75)
    rs = (0.4 * (C / C.shift(63) - 1) + 0.2 * (C / C.shift(126) - 1) + 0.2 * (C / C.shift(189) - 1) + 0.2 * (C / C.shift(252) - 1)).where(ok).rank(axis=1, pct=True) * 100
    F = C.ffill()
    cal = C.index
    fi = np.flatnonzero(~cal.to_period("M").duplicated())
    fi = fi[fi > 300]
    sig = fi - 1
    sec = pd.Series(PR.sectors("US"))
    cols = [c for c in C.columns if c in sec.index]
    r6 = (C / C.shift(126) - 1).iloc[sig].where(ok.iloc[sig]).clip(upper=4)
    sm = pd.DataFrame({n: r6[list(ix)].mean(axis=1).where(r6[list(ix)].notna().sum(axis=1) >= 5) for n, ix in sec[cols].groupby(sec[cols]).groups.items()}).rank(axis=1, pct=True)
    H = pd.DataFrame({c: sm[sec[c]] for c in cols}).reindex(columns=C.columns)
    B = dv.iloc[sig].where(ok.iloc[sig]).rank(axis=1, pct=True)
    R, T = rs.iloc[sig], tt.iloc[sig]
    spy = V.index_tr("US").reindex(cal).ffill()
    sr = spy.pct_change().fillna(0).values

    def acct(mask, kill=0.0, drop=(), need=3):
        out, old, contrib, cnt = np.full(len(cal), np.nan), {}, {}, []
        for k, a in enumerate(fi):
            b = fi[k + 1] if k + 1 < len(fi) else len(cal) - 1
            s = [x for x in mask.columns[mask.iloc[k].values] if x not in drop and np.isfinite(F[x].iat[a])]
            cnt.append(len(s))
            wS = min(1, len(s) / need) if len(s) < need else 1.0
            w = {x: wS / len(s) for x in s}
            idx = spy.iloc[a:b + 1].values / spy.iat[a]
            v = (1 - wS) * idx
            if s:
                M = F[s].iloc[a:b + 1].values / F[s].iloc[a].values
                M = np.minimum(M, 4)
                v = v + (M * (wS / len(s))).sum(axis=1)
                for x, z in zip(s, M[-1]):
                    contrib[x] = contrib.get(x, 0) + (z - 1) * w[x]
            r = v[1:] / v[:-1] - 1
            out[a + 1:b + 1] = r
            turn = sum(abs(w.get(x, 0) - old.get(x, 0)) for x in set(w) | set(old))
            if b > a:
                out[a + 1] -= turn * 0.001 + kill * 0.8 / 12 * wS
            old = w
        return pd.Series(out, index=cal), contrib, np.array(cnt)

    base = (T & (R >= 80)).fillna(False)
    per = [("1995~09", "1995", "2009"), ("2010~17", "2010", "2017"), ("2018~26", "2018", "2026"), ("2010~26", "2010", "2026")]
    bench = pd.Series(sr, index=cal)

    def line(nm, r):
        o = {"방법": nm}
        for pn, lo, hi in per:
            a = met(r.loc[lo:hi])
            o[pn] = f"{a[0] * 100:.1f}% ({a[1] * 100:.0f}%) {a[2]:.2f}"
        e = ((1 + r.loc["2010":]).resample("ME").prod() - (1 + bench.loc["2010":]).resample("ME").prod()).dropna()
        o["2010~ 월초과 t"] = round(e.mean() / (e.std() / np.sqrt(len(e))), 1)
        return o
    main_mask = base & (H >= 0.8) & (B >= 0.9)
    r0, con, cnt = acct(main_mask)
    rows = [line("SPY", bench), line("강한 업종의 큰 주도주", r0), line("큰 주도주 (업종 무관)", acct(base & (B >= 0.9))[0]), line("큰 종목 전체", acct((B >= 0.9))[0]),
            line("업종 강한 주도주 (크기 무관)", acct(base & (H >= 0.8))[0]), line("  매년 2% 가 -80% 로 사라짐 가정", acct(main_mask, 0.02)[0]), line("  매년 4% 〃", acct(main_mask, 0.04)[0])]
    top = sorted(con, key=con.get, reverse=True)[:5]
    rows.append(line(f"  기여 상위 5 뺌 {'·'.join(top)}", acct(main_mask, drop=top)[0]))
    print("연수익 (최대낙폭) 샤프")
    print(pd.DataFrame(rows).to_string(index=False))
    print("월 종목 수 (2010~) 중앙", int(np.median(cnt[-200:])), "3개 미만인 달", f"{np.mean(cnt[-200:] < 3) * 100:.0f}%")
    g = []
    for h in (0.7, 0.8, 0.9):
        for bb in (0.8, 0.9, 0.95):
            for q in (70, 80, 90):
                r = acct(T.fillna(False) & (R >= q) & (H >= h) & (B >= bb))[0]
                x = [met(r.loc[lo:hi]) for _, lo, hi in per[1:3]]
                y = [met(bench.loc[lo:hi]) for _, lo, hi in per[1:3]]
                g.append((h, bb, q, x[0][0] > y[0][0], x[1][0] > y[1][0], x[0][2] > y[0][2], x[1][2] > y[1][2], x[0][0] * 100, x[1][0] * 100))
    g = pd.DataFrame(g, columns=["업종", "크기", "RS", "수익10", "수익18", "샤프10", "샤프18", "r10", "r18"])
    print("\n기준 27가지: 지수보다 수익 높은 비율 검증 {:.0f}% 시험 {:.0f}% | 샤프 높은 비율 {:.0f}% / {:.0f}% | 두 기간 수익·샤프 모두 {:.0f}%".format(
        *(g[c].mean() * 100 for c in ("수익10", "수익18", "샤프10", "샤프18")), g[["수익10", "수익18", "샤프10", "샤프18"]].all(axis=1).mean() * 100))
    print(g.groupby("크기")[["r10", "r18"]].mean().round(1).to_dict("index"), g.groupby("업종")[["r10", "r18"]].mean().round(1).to_dict("index"))
    y = pd.concat([r0, bench], axis=1).loc["2000":]
    print("연도별 (방법/SPY):", {int(k): f"{((1 + v.iloc[:, 0]).prod() - 1) * 100:.0f}/{((1 + v.iloc[:, 1]).prod() - 1) * 100:.0f}" for k, v in y.groupby(y.index.year)})
    last = main_mask.iloc[-1]
    print("지금 해당:", [(c, sec.get(c)) for c in last.index[last.values]], "기준", cal[sig[-1]].date())


if __name__ == "__main__":
    main()
