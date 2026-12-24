"""S&P500 200일선 아래면 대피, 위면 주도주 추세추종 (2026-12-24 사용자 제안). python research/gate_trend.py US | KR

===== 결과 전에 고정 =====
핵심 질문: 200일선 대피의 효과와 '주도주를 고른' 효과를 나눈다. 그래서 비교 대상은 '같은 200일선 + 같은 대피 + 지수' 이다.
주도주 = 추세 조건 + RS 80 이상 + 거래대금 하한 (레이더와 같음). 20칸 동일 금액, 빈칸은 지수. 전날 종가 신호 -> 당일 종가 매매.
 T1 RS 높은 순으로 채우고 50일선 아래로 내려가면 매도
 T2 〃 200일선 아래로 내려가면 매도 (길게 추종)
 T3 〃 산 뒤 최고 종가에서 25% 내려오면 매도
 T4 매월 첫 거래일에 RS 상위 20 으로 교체
 T5 변동성 낮은 60% 안의 주도주만, 200일선 이탈 매도
 T6 강한 업종의 큰 주도주 매월 교체 (미국만. big_leader.py 에서 이미 본 단서라 '발견' 이지 검증이 아님. 대피를 붙인 결과만 새것)
관문: 미국주식 = S&P500 200일선. 한국주식 = S&P500 200일선(전날 미국 종가) 과 코스피 200일선 둘 다.
대피: 미국 = 중기채 50 + 방어 업종 50 (2002-08 이전은 3개월 국채), 한국 = 연 2.5% 현금. 비용 편도 주식 미국 0.1% 한국 0.25%, 지수·대피 0.05%. 세금 전.
기간: 검증 2010~17, 시험 2018~26 (한국 자료 2004~). 2010 이전은 참고로 적음.
합격: 1) 관문 붙인 지수보다 두 기간 모두 연수익·샤프 높음 + 합친 월 t >= 2.9 (2~2.9 단서)  2) 관문 붙인 '거래 가능한 전 종목 평균' 보다 두 기간 모두 높음
      3) 매매가 3일 늦어도 1)의 수익 유지  4) 기여 상위 5종목 빼도 유지
미국 자료는 현재 상장 종목뿐이라 개별주 쪽이 유리하게 나온다 (2번으로 일부 상쇄). 방법 6 + 5x2 = 16가지.
"""
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import priority as PR
import reval as V
from beat_index import met
from bt2 import MIN_VAL

PER = [("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026")]
tt_ = lambda d: d.mean() / (d.std() / np.sqrt(len(d)))
N = 20


def shelter_us(cal):
    import yfinance as yf
    y = yf.download(["IEF", "XLP", "XLU", "XLV", "^IRX"], start="1996-01-01", auto_adjust=True, progress=False)["Close"]
    bill = (y["^IRX"].reindex(cal).ffill() / 100 / 252).fillna(0)
    r = y[["IEF", "XLP", "XLU", "XLV"]].reindex(cal).ffill().pct_change(fill_method=None)
    return (0.5 * r["IEF"] + 0.5 * r[["XLP", "XLU", "XLV"]].mean(axis=1)).where(r["IEF"].notna(), bill).fillna(0)


def main(m, syms=None, idx=None, free_only=False):
    """syms: 살 수 있는 종목 제한(코스피/코스닥 나누기), idx: 빈칸을 채울 지수 일별 수익, free_only: 관문 없는 일별 수익만 돌려줌 (full_rules.py)"""
    pd.set_option("display.width", 250)
    px = B3.us_full() if m == "US" else B3.kr_full()
    st = "1996" if m == "US" else "2003"
    C = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32").loc[st:]
    W = pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float32").loc[st:]
    dv = (C * W).rolling(20, min_periods=15).mean()
    med = dv.median(axis=1).rolling(250, min_periods=20).mean()
    ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
    s50, s150, s200 = (C.rolling(n).mean() for n in (50, 150, 200))
    tr = (C > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(22)) & (C >= C.rolling(252).min() * 1.3) & (C >= C.rolling(252).max() * 0.75)
    rs = (0.4 * (C / C.shift(63) - 1) + 0.2 * (C / C.shift(126) - 1) + 0.2 * (C / C.shift(189) - 1) + 0.2 * (C / C.shift(252) - 1)).where(ok).rank(axis=1, pct=True) * 100
    lead = (tr & (rs >= 80)).fillna(False)
    if syms is not None:
        lead = lead & pd.Series(C.columns.isin(syms), index=C.columns)
    lr = np.log(C / C.shift(1)).clip(-.4, .4)
    vq = lr.rolling(120, min_periods=100).std().where(ok).rank(axis=1, pct=True)
    cal, cols = C.index, list(C.columns)
    n = len(cal)
    F = C.ffill()
    ret = (F / F.shift(1) - 1).clip(-.5 if m == "US" else -.4, 1 if m == "US" else .5).fillna(0).values
    fv, gone = F.values, C.isna().rolling(10).sum().ge(10).values
    b50, b200 = (F < s50.ffill()).values, (F < s200.ffill()).values
    ix = V.index_tr(m).reindex(cal).ffill().pct_change().fillna(0)
    if idx is not None:
        ix = idx.reindex(cal).fillna(0)
    g = bt3._index_close("US").dropna()
    gu = (g > g.rolling(200).mean()).astype(float)
    if m == "US":
        gates = {"S&P": gu.shift(1).reindex(cal).ffill().fillna(0).values > 0}
        sh, cost = shelter_us(cal), 0.001
    else:                                                   # 한국 t 일 매매에는 t-1 일까지의 미국 종가만
        k = bt3._index_close("KR").dropna()
        us = pd.Series(gu.values, gu.index + pd.Timedelta(days=1))
        gates = {"S&P": us.reindex(cal.union(us.index)).ffill().reindex(cal).fillna(0).values > 0,
                 "코스피": (k > k.rolling(200).mean()).astype(float).shift(1).reindex(cal).ffill().fillna(0).values > 0}
        sh, cost = pd.Series(0.025 / 252, cal), 0.0025
    always = np.ones(n, bool)
    ixv, shv = ix.values, sh.values
    ew = pd.Series(np.nan_to_num(np.nanmean(np.where(ok.shift(1).fillna(False).values.astype(bool), ret, np.nan), axis=1)), cal)
    rv, first = rs.fillna(-1).values, ~cal.to_period("M").duplicated()

    def order(mask):
        q = np.where(mask.values, rv, -1)
        o = np.argsort(-q, axis=1, kind="stable")[:, :80]
        return [o[i][q[i][o[i]] > 0] for i in range(n)]
    O = {"all": order(lead), "low": order(lead & (vq <= .6))}
    if m == "US":
        sec = pd.Series(PR.sectors("US"))
        have = [c for c in cols if c in sec.index]
        r6 = (C / C.shift(126) - 1).where(ok).clip(upper=4)
        sm = pd.DataFrame({k: r6[list(z)].mean(axis=1).where(r6[list(z)].notna().sum(axis=1) >= 5) for k, z in sec[have].groupby(sec[have]).groups.items()}).rank(axis=1, pct=True)
        H = pd.DataFrame({c: sm[sec[c]] for c in have}).reindex(columns=cols)
        O["big"] = order(lead & (H >= .8) & (dv.where(ok).rank(axis=1, pct=True) >= .9))

    def sim(kind, gate, src="all", late=0, skip=frozenset()):
        """값 = 계좌 1 기준. 관문은 늦춤에도 같은 규칙으로 늦춤."""
        out = np.zeros(n)
        pos, peak, con, nt, hold = {}, {}, {}, 0, []
        idx, shl = 0.0, 1.0                                  # 지수, 대피 금액
        for t in range(260 + late, n):
            v0 = sum(pos.values()) + idx + shl
            for s in pos:
                d = pos[s] * ret[t, s]
                con[s] = con.get(s, 0) + d / v0
                pos[s] += d
                peak[s] = max(peak[s], fv[t, s])
            idx *= 1 + ixv[t]
            shl *= 1 + shv[t]
            v = sum(pos.values()) + idx + shl
            u, fee, x = t - 1 - late, 0.0, {}
            if not gate[t - late]:
                if pos or idx:
                    fee = sum(pos.values()) * cost + idx * .0005 + (v * .0005)
                    nt += len(pos)
                    pos, peak, idx, shl = {}, {}, 0.0, v
            else:
                cash = 0.0
                if shl:
                    fee += shl * .0005
                    cash, shl, fresh = shl, 0.0, True
                else:
                    fresh = False
                cand = [s for s in O[src][u] if s not in skip]
                if kind in ("month", "big"):
                    if first[t] or fresh:
                        new = cand[:N] if kind == "month" else cand
                        k = len(new)
                        full = N if kind == "month" else max(k, 3)
                        tgt = {s: v / full for s in new}
                        turn = sum(abs(tgt.get(s, 0) - pos.get(s, 0)) for s in set(tgt) | set(pos))
                        ni = v - sum(tgt.values())
                        fee += turn * cost + abs(ni - idx) * .0005
                        nt += len(set(pos) - set(tgt))
                        pos, idx = tgt, ni
                        peak = {s: fv[t, s] for s in tgt}
                else:
                    for s in list(pos):
                        q = b50[u, s] if kind == "50" else b200[u, s] if kind == "200" else fv[u, s] < peak[s] * .75
                        if q or gone[t, s]:
                            fee += pos[s] * cost
                            cash += pos.pop(s)
                            peak.pop(s)
                            nt += 1
                    idx += cash
                    fee += cash * .0005
                    for s in cand:
                        if len(pos) >= N:
                            break
                        if s in pos or gone[t, s] or (kind == "50" and b50[u, s]):
                            continue
                        a = min(v / N, idx)
                        if a < v / N * .2:
                            break
                        pos[s], peak[s] = a, fv[t, s]
                        idx -= a
                        fee += a * (cost + .0005)
                hold.append(len(pos))
            tot = sum(pos.values()) + idx + shl
            f = 1 - fee / tot
            pos = {s: z * f for s, z in pos.items()}
            idx, shl = idx * f, shl * f
            out[t] = tot * f / v0 - 1
        yrs = (n - 260) / 252
        return pd.Series(out, cal).iloc[260 + late:], con, nt / yrs, np.mean(hold) if hold else 0

    def gated(r, gate, c):
        q = pd.Series(gate, cal)
        return (r.where(q.shift(1).fillna(False).astype(bool), sh) - q.astype(int).diff().abs().fillna(0) * c)   # 당일 종가에 갈아타므로 하루 뒤부터
    pre = ("참고~09", "1998" if m == "US" else "2005", "2009")
    f3 = lambda x, a, b: "{:.1f}%({:.0f}) {:.2f}".format(*[u * w for u, w in zip(met(x.loc[a:b]), (100, 100, 1))])
    fm = lambda x: {p: f3(x, a, b) for p, a, b in [pre] + PER}
    mo = lambda x: (1 + x.loc["2010":]).resample("ME").prod() - 1
    gm = lambda x: [met(x.loc[a:b]) for _, a, b in PER]
    M = [("T1 50일선 이탈 매도", "50", "all"), ("T2 200일선 이탈 매도", "200", "all"), ("T3 고점 -25% 매도", "trail", "all"), ("T4 매월 RS 상위 20", "month", "all"), ("T5 낮은 변동성·200일선", "200", "low")]
    if m == "US":
        M.append(("T6 강한 업종 큰 주도주(이미 본 단서)", "big", "big"))
    if free_only:
        return {nm: sim(kind, always, src)[0] for nm, kind, src in M}
    for gn, gate in gates.items():
        gi, gw = gated(ix, gate, .001), gated(ew, gate, .0015)
        print(f"\n===== {m} 주식, 관문 {gn} 200일선 | 관문 열린 날 {gate[cal >= '2010'].mean() * 100:.0f}%, 전환 연 {np.abs(np.diff(gate[cal >= '2010'].astype(int))).sum() / 17:.1f}번 | 자료 끝 {cal[-1].date()}")
        rows = [{"방법": "지수 그냥 보유", **fm(ix)}, {"방법": "관문+지수", **fm(gi)}, {"방법": "관문+전 종목 평균", **fm(gw)}]
        i0, w0 = gm(gi), gm(gw)
        for nm, kind, src in M:
            r, con, nt, h = sim(kind, gate, src)
            top = sorted(con, key=con.get, reverse=True)[:5]
            c = gm(r)
            t = tt_(mo(r) - mo(gi))
            win = all(a[0] > b[0] and a[2] > b[2] for a, b in zip(c, i0))
            up = lambda x: all(a[0] > b[0] for a, b in zip(gm(x), i0))
            late, less, free = sim(kind, gate, src, 3)[0], sim(kind, gate, src, 0, frozenset(top))[0], sim(kind, always, src)[0]
            j = ("O" if win and t >= 2.9 else "△" if win and t >= 2 else "X") + ("O" if all(a[0] > b[0] for a, b in zip(c, w0)) else "X") + ("O" if up(late) else "X") + ("O" if up(less) else "X")
            rows.append({"방법": nm, **fm(r), "관문지수 대비 t": round(t, 1), "전종목 대비 t": round(tt_(mo(r) - mo(gw)), 1), "3일 늦게": "/".join(f"{a[0] * 100:.0f}" for a in gm(late)), "상위5 뺌": "/".join(f"{a[0] * 100:.0f}" for a in gm(less)),
                         "관문 없이": "/".join(f"{a[0] * 100:.0f}({a[1] * 100:.0f})" for a in gm(free)), "연 매도": int(nt), "보유": round(h, 1), "1지수 2전종목 3늦춤 4상위뺌": j})
            if kind in ("200", "big", "month") and src != "low":
                y = pd.concat([r, gi, ix], axis=1).loc["2005":]
                print(nm, "연도별 (방법/관문지수/지수):", {int(k): "/".join(f"{((1 + z[c]).prod() - 1) * 100:.0f}" for c in range(3)) for k, z in y.set_axis(range(3), axis=1).groupby(y.index.year)})
        print(pd.DataFrame(rows).fillna("").to_string(index=False))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
