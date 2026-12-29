"""시총 상위 10개 기업: (1) 같은 비율 보유·교체 (2) 200주선에 닿으면 분할매수 (2026-12-29 사용자 요청)
python research/top10_rules.py data ; US|KS|KQ (동시에 돌려도 됨) ; sum

===== 결과 전에 고정 =====
시장: 미국·코스피·코스닥 각각의 시총 상위 10 (topcap_data.py, 그 당시 시총). 계좌는 세 시장 1/3씩, 1월 첫 거래일 재조정, 원화, 2005-06~.

방법 1 (같은 비율): 매월 첫 거래일에 전날 시총으로 상위 10을 확인. 명단이 바뀐 달에만 빠진 회사를 팔고 새 회사를 넣어 10개를 똑같이 맞춤. 안 바뀌면 그대로 둠. 그날 종가에 거래.
 1A 지금 규칙(v6.5) + 방법 1: 지금 운영 계좌에서 그 시장 지수가 200일선 위(상승장·조정장)이고 규칙이 지수를 들고 있는 날의 지수 몫만 10종목으로 바꿈.
    하락장·고물가·코스닥 쉬는 기간·코스피 짝수해 절반·한국 개별주 규칙은 그대로.
    주 결과 = 홀수해 2배인 날도 10종목으로 / 보조 = 2배인 날은 지수 2배 유지. 세 시장 모두 + 한 시장씩.
 1B 방법 1만: 국면·대피 없이 늘 10종목. 비교 = 같은 시장 지수를 1/3씩 그냥 보유, 그리고 지금 운영.
 확인용: 교체 확인을 날마다·매주·분기마다 / 매월 무조건 똑같이 맞춤 / 비용 2배 / 한국 주식수 가정 B

방법 2 (200주선 분할매수)만: 200주선 = 지난주까지 끝난 200개 주봉 종가 평균 (200주가 안 된 회사는 사지 않음). 배당 반영 전 가격 = 차트에서 보는 선.
 시작: 이번 달 상위 10에 있는 회사의 장중 저가가 200주선 이하. 기준가 = 그날의 200주선. 단계 가격에 지정가 (시가가 더 낮으면 시가). 상위 10에서 빠지면 더 사지 않음.
 다시 시작: 종가가 200주선의 1.1배를 넘은 뒤 다시 닿을 때.
 놀고 있는 돈: 단기 이자 (미국 = 달러 3개월 국채 -0.1%, 한국 = 기준금리 -0.2%). 보조로 '놀고 있는 돈은 지수' 도 적음 (방법 2만 쓴 것이 아니므로 판정에는 안 씀).
 사용자가 정하지 않은 파는 규칙도 함께 고름. 격자 = 분할 7 × 한 회사 최대 비중 6 (10,15,20,30,50,100%) × 파는 규칙 4 (안 팜 / 상위 10에서 빠지면 / 평균 매수가 +50% / +100%) = 168.
 최적화: 세 시장 계좌로 2005-06~2015 에서 샤프(이자 초과)가 가장 높은 하나를 고르고 2016~2026 은 고른 뒤에만 봄. 수익이 가장 높은 것(최대 낙폭이 지수 보유보다 깊지 않은 것 중)도 함께 적음.
 최적화가 믿을 만한지: 앞뒤 기간의 168개 순위 상관, 뒤 기간에서 고른 것의 순위. 시장마다 따로 고른 것도 적음. 전체 기간으로 고른 최적값은 '참고' 로만 적음.
 진단: 200주선에 처음 닿은 뒤 1년·3년 수익 - 같은 기간 지수 수익.

판정 (1A 는 지금 운영 대비, 1B·2 는 지수 보유 대비, 지금 운영과의 비교도 함께):
 합격 = 2005~09, 2010~17, 2018~26 세 구간 모두 연수익과 샤프가 높고 월 차이 t >= 2.9 (2~2.9 단서). 방법 2 는 고르는 데 안 쓴 2016~26 에서도 높아야 함.
비용: 한 번에 미국 0.15%, 한국 0.3%, 지수 ETF 0.1%. 한계: 세금 없음, 한국 배당 제외(지수·종목 똑같이), 미국은 배당 포함, 한국 과거 시총은 근사값.
이미 본 것: bull_rules.py 에서 상승장만·분기 교체·매일 맞춤으로 바꾼 것이 지금 운영보다 나빴고(19.7% vs 20.7%), 계속 보유는 미국 12.4% vs 지수 10.7%, 코스피 5.1 vs 8.2, 코스닥 5.4 vs 2.1. 방법 2 는 처음 봄.
"""
import contextlib
import io
import pickle
import sys

import numpy as np
import pandas as pd

with contextlib.redirect_stdout(io.StringIO()):
    import bt3
    import bt3_data as B3
    import full_rules as FR
    import live_engine as LE
    import topcap_data as TC

P3 = [("05~09", "2005", "2009"), ("10~17", "2010", "2017"), ("18~26", "2018", "2026")]
TR, TE = ("2005-06", "2015"), ("2016", "2026")
KN = {"US": "미국", "KS": "코스피", "KQ": "코스닥"}
FEE = {"US": .0015, "KS": .003, "KQ": .003}
SCHED = {"한 번에": ((0,), (1,)), "3번 0·-10·-20% 같은 금액": ((0, .1, .2), (1, 1, 1)), "3번 0·-10·-20% 1:2:3": ((0, .1, .2), (1, 2, 3)), "5번 0~-20% 같은 금액": ((0, .05, .1, .15, .2), (1,) * 5),
         "4번 0~-30% 1:2:3:4": ((0, .1, .2, .3), (1, 2, 3, 4)), "4번 0·-15·-30·-45% 같은 금액": ((0, .15, .3, .45), (1,) * 4), "매달 6번 같은 금액": (None, (1,) * 6)}
CAPS = (.1, .15, .2, .3, .5, 1.0)
EXITS = {"안 팜": None, "10위 밖이면": "out", "+50%": .5, "+100%": 1.0}
GRID = [(s, c, e) for s in SCHED for c in CAPS for e in EXITS]
BOK = {"2005-01": 3.25, "2005-10": 3.5, "2005-12": 3.75, "2006-02": 4, "2006-06": 4.25, "2006-08": 4.5, "2007-07": 4.75, "2007-08": 5, "2008-08": 5.25, "2008-10": 4.5, "2008-11": 4, "2008-12": 3, "2009-01": 2.5, "2009-02": 2, "2010-07": 2.25, "2010-11": 2.5,
       "2011-01": 2.75, "2011-03": 3, "2011-06": 3.25, "2012-07": 3, "2012-10": 2.75, "2013-05": 2.5, "2014-08": 2.25, "2014-10": 2, "2015-03": 1.75, "2015-06": 1.5, "2016-06": 1.25, "2017-11": 1.5, "2018-11": 1.75, "2019-07": 1.5, "2019-10": 1.25,
       "2020-03": .75, "2020-05": .5, "2021-08": .75, "2021-11": 1, "2022-01": 1.25, "2022-04": 1.5, "2022-05": 1.75, "2022-07": 2.25, "2022-08": 2.5, "2022-10": 3, "2022-11": 3.25, "2023-01": 3.5, "2024-10": 3.25, "2024-11": 3, "2025-02": 2.75, "2025-05": 2.5}   # 한국은행 기준금리 (기억으로 적음, 2025-05 뒤는 그대로 둠)
OHLC_US = TC.BT / "top10_us_ohlc.pkl"
FILE = lambda k: bt3.OUT / f"top10_{k}.pkl"


def rank10(k, var="A"):
    """날짜 × 종목: 그날 종가 시총으로 상위 10인지"""
    d = TC._load("US" if k == "US" else k, var)
    if k != "US":
        kq = TC._load.meta["kosdaq"]
        d = d[[c for c in d.columns if c in (TC.KQ_C if k == "KQ" else TC.KS_C)]].copy()
        for c in d.columns:
            on_kq = np.full(len(d), kq[c]) | ((d.index < pd.Timestamp(TC.MOVED[c])) if c in TC.MOVED else False)
            d[c] = d[c].where(on_kq == (k == "KQ"))
    return d.rank(axis=1, ascending=False, method="first") <= 10


def data():
    import yfinance as yf
    r = rank10("US").loc["2005-05":]
    s = sorted(r.columns[r.any()])
    d = yf.download(s, start="1995-01-01", auto_adjust=False, actions=False, progress=False, group_by="ticker")
    out = {c: d[c].dropna(subset=["Close"]) for c in s}
    pickle.dump(out, open(OHLC_US, "wb"))
    print("미국", len(out), {c: str(x.index[0].date()) for c, x in out.items()}, "끝", max(x.index[-1] for x in out.values()).date())


def market(k, idx, var="A", ma=200):
    """그 시장의 배열 묶음 (달력 idx)"""
    mem = rank10(k, var)
    cols = sorted(mem.columns[mem.loc["2005-05":].any()])
    raw = pickle.load(open(OHLC_US, "rb")) if k == "US" else {c: LE.PX["KR"][c] for c in cols}
    A = {x: np.full((len(idx), len(cols)), np.nan) for x in ("o", "h", "l", "c", "r", "m")}
    odd = []
    for j, c in enumerate(cols):
        d = raw[c].loc["1995":].astype(float)
        p = d["Close"]
        t = (d["Adj Close"] if k == "US" else p).pct_change().fillna(0)
        f = pd.Series(1.0, d.index)
        if k != "US":                                         # 가격제한폭을 넘는 날 = 감자·재상장 기준가 변경 -> 수익 0, 옛 가격을 맞춤. 상장폐지 직전 정리매매(제한폭 없음)는 그대로
            lim = np.where(d.index < "2015-06-15", .16, .31)
            bad = (t.abs() > lim) & (np.arange(len(d)) > 5)
            if d.index[-1] < pd.Timestamp("2026-06"):
                bad &= np.arange(len(d)) < len(d) - 30
            odd += [(c, str(a.date()), round(b, 2)) for a, b in t[bad].items() if a > pd.Timestamp("2001")]
            f = (1 + t.where(bad, 0.0))[::-1].cumprod()[::-1].shift(-1).fillna(1.0)      # 그 뒤의 기준가 변경을 옛 가격에 곱함
            t = t.where(~bad, 0.0)
            live = d["Volume"] > 0
        else:
            live = pd.Series(True, d.index)
        q = d[["Open", "High", "Low", "Close"]].mul(f, axis=0)
        w = q["Close"].resample("W-FRI").last().dropna()
        m = w.rolling(ma).mean()
        m.index = m.index + pd.Timedelta(days=1)              # 끝난 주만: 토요일부터 씀
        g = q.reindex(idx)
        z = live.reindex(idx).fillna(False).astype(bool).values
        for a, b in (("o", "Open"), ("h", "High"), ("l", "Low")):
            A[a][:, j] = np.where(z, g[b].values, np.nan)
        e = (1 + t).cumprod().reindex(idx.union(d.index)).ffill().reindex(idx)
        A["c"][:, j] = g["Close"].ffill().values
        A["r"][:, j] = e.pct_change().fillna(0).values
        A["m"][:, j] = m.reindex(idx.union(m.index)).ffill().reindex(idx).values
    M = mem[cols]
    i = M.index.searchsorted(idx) - 1                          # 전날 종가 시총
    A["mem"] = M.values[np.maximum(i, 0)]
    A["cols"], A["idx"], A["odd"] = cols, idx, odd
    return A


def first_of(idx, f):
    if f == "D":
        return np.ones(len(idx), bool)
    return ~idx.to_period(f).duplicated()


def equal10(A, fee, on=None, freq="M", always=False):
    """방법 1. 현지 통화 일별 수익 (안의 교체 비용 포함), 연 교체율. on 이 켜지는 날은 새로 똑같이 삼 (그 비용은 밖에서)."""
    n, N = A["r"].shape
    on = np.ones(n, bool) if on is None else on
    chk = first_of(A["idx"], freq)
    v, now, out, turn = np.zeros(N), None, np.zeros(n), 0.0
    for t in range(n):
        if chk[t] or now is None:
            new = A["mem"][t]
        else:
            new = now
        if not on[t]:
            v[:] = 0
            now = new
            continue
        if v.sum() == 0:
            now = new
            v = now / now.sum()
        v = v * (1 + A["r"][t])
        s = v.sum()
        if chk[t] and (always or not np.array_equal(new, now)):
            tg = new / new.sum() * s
            x = np.abs(tg - v).sum()
            turn += x / s / 2
            v = tg * (1 - x * fee / s)
            now = new
        out[t] = v.sum() - 1
        v = v / v.sum()
    return out, turn / (on.sum() / 252)


def touch(A, k, sched, cap, ex, cash, fee, fill="limit", freq="M", log=None):
    """방법 2. 현지 통화 일별 수익, 평균 주식 비중"""
    lv, wt = SCHED[sched]
    ex = EXITS.get(ex, ex)
    wt = np.array(wt, float) / sum(wt)
    n, N = A["r"].shape
    o, h, l, c, r, m, mem = (A[x] for x in ("o", "h", "l", "c", "r", "m", "mem"))
    chk = first_of(A["idx"], freq)
    hit = l <= m
    v, un, cost = np.zeros(N), np.zeros(N), np.zeros(N)         # 가치, 주식 수(가격 기준), 든 돈
    C, out, ex_ = 1.0, np.zeros(n), np.zeros(n)
    camp, armed, held = {}, np.ones(N, bool), set()
    top, pend = np.zeros(N, bool), []
    eq = 1.0
    up = c > 1.1 * m
    for t in range(n):
        C *= 1 + cash[t]
        for j in held:
            v[j] *= 1 + r[t, j]
        if chk[t] or t == 0:
            top = mem[t]
        # 하루 늦게 사는 경우: 전날 주문을 오늘 종가에
        for j, a in pend:
            a = min(a, C / (1 + fee))
            if a > 1e-9 and np.isfinite(o[t, j]):
                C -= a * (1 + fee)
                v[j] += a
                un[j] += a / c[t, j]
                cost[j] += a
                held.add(j)
        pend = []
        if ex is not None:
            for j in list(held):
                p = None
                if ex == "out":
                    if chk[t] and not top[j] and np.isfinite(o[t, j]):
                        p = c[t, j]
                else:
                    g = cost[j] / un[j] * (1 + ex)
                    if h[t, j] >= g:
                        p = max(g, o[t, j])
                if p:
                    x = v[j] * p / c[t, j]
                    C += x * (1 - fee)
                    if log is not None:
                        log.append((A["idx"][t], A["cols"][j], "매도", p, x / eq, p * un[j] / cost[j] - 1))
                    v[j] = un[j] = cost[j] = 0
                    held.discard(j)
                    camp.pop(j, None)
                    armed[j] = False
        for j in np.flatnonzero(up[t] & (~armed | np.isin(np.arange(N), list(camp)))) if camp or not armed.all() else ():
            camp.pop(j, None)
            armed[j] = True
        for j in np.flatnonzero(top & hit[t]):
            if j not in camp and armed[j]:
                camp[j] = [m[t, j], 0, t]
                armed[j] = False
        for j in list(camp):
            if not top[j] or not np.isfinite(o[t, j]):
                continue
            a0, k0, t0 = camp[j]
            while k0 < len(wt):
                if lv is None:
                    if t < t0 + 21 * k0 or (k0 and c[t, j] > m[t, j]):
                        break
                    p = min(o[t, j], a0) if k0 == 0 else c[t, j]
                else:
                    g = a0 * (1 - lv[k0])
                    if l[t, j] > g:
                        break
                    p = min(o[t, j], g)
                a = min(wt[k0] * cap * eq, cap * eq - v[j] - sum(x for q, x in pend if q == j))
                k0 += 1
                if a <= 1e-9:
                    continue
                if fill == "next":
                    pend.append((j, a))
                    continue
                a = min(a, C / (1 + fee))
                if a <= 1e-9:
                    continue
                C -= a * (1 + fee)
                v[j] += a * c[t, j] / p
                un[j] += a / p
                cost[j] += a
                held.add(j)
                if log is not None:
                    log.append((A["idx"][t], A["cols"][j], f"매수{k0}", p, a / eq, np.nan))
            camp[j][1] = k0
        s = C + sum(v[j] for j in held)
        out[t], ex_[t] = s / eq - 1, 1 - C / s
        eq = s
    return out, ex_


def krw(k, S, x):
    return pd.Series((1 + np.asarray(x)) * (1 + S[k]["fx"].values) - 1, S[k].index)


def cash_of(k, idx):
    if k == "US":
        return (LE.etf()["^IRX"].dropna() / 100 - .001).shift(1).reindex(idx, method="ffill").values / 252
    b = pd.Series(BOK)
    b.index = pd.to_datetime(b.index + "-15")
    return (b.reindex(idx.union(b.index)).ffill().reindex(idx).values / 100 - .002) / 252


def sleeve(k, S, A=None, keep2=False, cx=1, **o):
    """칸 수익. A=None: 지금 규칙의 지수 부분"""
    s = S[k]
    if A is None:
        return FR.sleeve(S, k) - (cx - 1) * (s["w"] * s["L"]).diff().abs().fillna(0) * .001
    st = LE.stage(LE.ALLOC[k])
    i = st.index.searchsorted(s.index) - 1
    z = np.isin(st.values[np.maximum(i, 0)].astype(str), ("상승장", "조정")) & (s["w"].values > 0) & ~s["hot"].values.astype(bool)
    if keep2:
        z &= s["L"].values < 2
    b, _ = equal10(A, FEE[k] * cx, z, **o)
    w, L = s["w"].values, s["L"].values
    ix = np.where(L >= 2, s["i2"], s["i"])
    d = lambda x: np.abs(np.diff(x, prepend=x[0]))
    r = w * np.where(z, krw(k, S, b).values, ix) + (1 - w) * s["off"].values - cx * (d(w * L * ~z) * .001 + d(w * z) * FEE[k])
    return pd.Series(r, s.index)


def events(A, k, S):
    """200주선에 처음 닿은 날들: 그날 종가에 사서 1년·3년 뒤, 같은 기간 지수와 차이 (현지 통화)"""
    tr = np.cumprod(1 + A["r"], axis=0)
    ix = np.cumprod(((1 + S[k]["i"]) / (1 + S[k]["fx"])).values)
    chk, top, rows, armed = first_of(A["idx"], "M"), None, [], np.ones(len(A["cols"]), bool)
    for t in range(len(A["idx"])):
        if chk[t] or top is None:
            top = A["mem"][t]
        armed |= A["c"][t] > 1.1 * A["m"][t]
        for j in np.flatnonzero(top & armed & (A["l"][t] <= A["m"][t])):
            armed[j] = False
            e = {"k": k, "d": A["idx"][t], "s": A["cols"][j]}
            for nm, q in (("1년", 252), ("3년", 756)):
                if t + q < len(tr):
                    e[nm], e[nm + "초과"] = tr[t + q, j] / tr[t, j] - 1, tr[t + q, j] / tr[t, j] - ix[t + q] / ix[t]
            rows.append(e)
    return pd.DataFrame(rows)


def tests():
    """손으로 답을 아는 작은 예로 엔진 확인"""
    idx = pd.bdate_range("2020-01-01", periods=60)
    c = np.full((60, 2), 100.0)
    c[10:, 0], c[20:, 0], c[40:, 0] = 90, 80, 160
    A = {"o": c.copy(), "h": c.copy(), "l": c.copy(), "c": c, "m": np.full((60, 2), 95.0), "mem": np.ones((60, 2), bool), "idx": idx, "cols": ["a", "b"]}
    A["r"] = np.vstack([np.zeros(2), c[1:] / c[:-1] - 1])
    z = np.zeros(60)
    x, _ = touch(A, "US", "한 번에", .5, None, z, 0)             # 90에 절반 -> 160
    assert np.isclose(np.prod(1 + x), .5 + .5 * 160 / 90)
    x, _ = touch(A, "US", "한 번에", .5, .5, z, 0)               # 90 x 1.5 = 135 목표, 시가 160 에 팔림
    assert np.isclose(np.prod(1 + x), .5 + .5 * 160 / 90)
    x, _ = touch(A, "US", "3번 0·-10·-20% 같은 금액", .6, None, z, 0)   # 기준 95: 90 에서 1차, 80 에서 2차(85.5), 3차(76)는 안 닿음
    e1 = .8 + .2 * 80 / 90
    assert np.isclose(np.prod(1 + x), .8 - .2 * 1 + .2 * 160 / 90 + .2 * 160 / 80, atol=1e-9), (np.prod(1 + x), e1)
    A["mem"] = np.zeros((60, 2), bool)
    A["mem"][:, 0] = True
    A["mem"][30:, 0], A["mem"][30:, 1] = False, True
    x, tn = equal10(A, 0.001)                                  # 3월 첫날(42번째)에 교체: 그 전 100->160
    assert np.isclose(np.prod(1 + x), 1.6 * (1 - .002)), np.prod(1 + x)
    print("작은 예 검사 통과")


def one(k):
    tests()
    S = LE.index_rules()
    idx = S[k].index
    A = market(k, idx)
    print(k, "종목", len(A["cols"]), "| 기간", idx[0].date(), idx[-1].date(), "| 월별 상위 10 개수", set(A["mem"][first_of(idx, "M")][1:].sum(1)), "| 기준가 변경으로 본 날", A["odd"])
    t = None if k == "US" else LE.pick(k)
    full = lambda b: b if t is None else LE.sim(k, t, b)[0]
    out = {"fx": S[k]["fx"], "hold": S[k]["i"], "now": full(sleeve(k, S)), "now 비용2": full(sleeve(k, S, cx=2)), "1A": full(sleeve(k, S, A)), "1A 2배유지": full(sleeve(k, S, A, True)), "1A 비용2": full(sleeve(k, S, A, cx=2))}
    assert abs(out["now"] - (LE.live(k, S)[0] if k != "US" else FR.sleeve(S, k))).max() < 1e-12
    b, tn = equal10(A, FEE[k])
    out["1B"], out["교체"] = krw(k, S, b), tn
    AB = market(k, idx, "B") if k != "US" else A
    for nm, a, kw, cx in (("날마다", A, dict(freq="D"), 1), ("매주", A, dict(freq="W"), 1), ("분기", A, dict(freq="Q"), 1), ("매월 무조건", A, dict(always=True), 1), ("비용2", A, {}, 2), ("주식수B", AB, {}, 1)):
        r, tn = equal10(a, FEE[k] * cx, **kw)
        out["1B " + nm] = krw(k, S, r)
        out["교체 " + nm] = tn
        if nm != "비용2":
            out["1A " + nm] = full(sleeve(k, S, a, **kw))
    csh = cash_of(k, idx)
    out["cash"] = krw(k, S, csh)
    ix = ((1 + S[k]["i"]) / (1 + S[k]["fx"]) - 1).values
    for g in GRID:
        r, e = touch(A, k, *g, csh, FEE[k])
        out["2", g], out["w", g] = krw(k, S, r), pd.Series(e, idx)
    for g in GRID:
        if g[1] in (.1, .2, .5):
            out["2지수", g] = krw(k, S, touch(A, k, *g, ix, FEE[k])[0])
    out["ev"] = events(A, k, S)
    pickle.dump(out, open(FILE(k), "wb"))
    pickle.dump(A, open(bt3.OUT / f"top10_arr_{k}.pkl", "wb"))
    print(k, "끝")


f3 = lambda x: "{:.1f}%({:.0f}) {:.2f}".format(x[0] * 100, x[1] * 100, x[2])
mo = lambda r: (1 + r).resample("ME").prod() - 1


def row(nm, r, base, p2=False):
    P = P3 + ([("16~26", "2016", "2026")] if p2 else [])
    x, y = [FR.met(r.loc[a:b]) for _, a, b in P], [FR.met(base.loc[a:b]) for _, a, b in P]
    cg, sh = [u[0] > v[0] for u, v in zip(x, y)], [u[2] > v[2] for u, v in zip(x, y)]
    t = FR.tt(mo(r) - mo(base))
    v = ("합격" if t >= 2.9 else "단서" if t >= 2 else "둘 다 위, 약함") if all(cg + sh) else "수익만 위" if all(cg) else "-"
    return {"방법": nm, **{p: f3(u) for (p, _, _), u in zip(P, x)}, "전체": f3(FR.met(r)), "t": round(t, 1), "수익": "".join("XO"[c] for c in cg), "샤프": "".join("XO"[c] for c in sh), "판정": v}


def total():
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 80)
    pd.set_option("display.max_rows", 500)
    R = {k: pickle.load(open(FILE(k), "rb")) for k in KN}
    end = min(R[k]["now"].index[-1] for k in R)
    acct = lambda key, ks=None: FR.account({k: R[k][key] if ks is None or k in ks else R[k]["now"] for k in R}).loc[:end]
    now, hold = acct("now"), acct("hold")
    print("끝 날짜", end.date(), "\n\n===== 1A 지금 규칙 + 방법 1 (비교: 지금 운영)")
    rows = [row("지금 운영", now, now), row("세 시장 모두", acct("1A"), now)] + [row(f" {KN[k]}만", acct("1A", (k,)), now) for k in R]
    rows += [row("세 시장, 2배인 날은 지수 2배", acct("1A 2배유지"), now)] + [row(f" {KN[k]}만, 2배 유지", acct("1A 2배유지", (k,)), now) for k in R]
    rows += [row("세 시장, 확인 " + x, acct("1A " + x), now) for x in ("날마다", "매주", "분기", "매월 무조건", "주식수B")] + [row("세 시장, 비용 2배 (비교도 2배)", acct("1A 비용2"), acct("now 비용2"))]
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n===== 1B 방법 1만 (비교: 지수 보유)")
    rows = [row("지수 보유 (세 시장)", hold, hold), row("방법 1만 (세 시장)", acct("1B"), hold)] + [row(" 확인 " + x, acct("1B " + x), hold) for x in ("날마다", "매주", "분기", "매월 무조건", "비용2", "주식수B")]
    for k in R:
        h = R[k]["hold"].loc[:end]
        rows += [row(f"{KN[k]} 지수 보유", h, h), row(f"{KN[k]} 방법 1만", R[k]["1B"].loc[:end], h)]
    print(pd.DataFrame(rows).to_string(index=False))
    print("연 교체율", {KN[k]: {x or "매월": round(R[k]["교체" + (" " + x if x else "")], 2) for x in ("", "날마다", "매주", "분기", "매월 무조건")} for k in R}, "| 1B 지금 운영 대비 t", round(FR.tt(mo(acct("1B")) - mo(now)), 1))

    print("\n===== 2 200주선 분할매수만 (비교: 지수 보유)")
    cash = acct("cash")
    Z = {g: acct(("2", g)) for g in GRID}
    shx = lambda r, c, p: (r - c).loc[p[0]:p[1]].mean() / (r - c).loc[p[0]:p[1]].std() * np.sqrt(252)
    q = pd.DataFrame([{"g": g, "tr_s": shx(Z[g], cash, TR), "te_s": shx(Z[g], cash, TE), **dict(zip(("tr_c", "tr_d"), FR.met(Z[g].loc[TR[0]:TR[1]])[:2])), **dict(zip(("te_c", "te_d"), FR.met(Z[g].loc[TE[0]:TE[1]])[:2])), "all_s": shx(Z[g], cash, ("2005", "2026"))} for g in GRID])
    hd = FR.met(hold.loc[TR[0]:TR[1]])
    a = q.loc[q.tr_s.idxmax(), "g"]
    b = q[q.tr_d >= hd[1]].sort_values("tr_c").iloc[-1]["g"]
    c = q.loc[q.all_s.idxmax(), "g"]
    print("지수 보유 이자 초과 샤프", round(shx(hold, cash, TR), 2), round(shx(hold, cash, TE), 2), "| 지금 운영", round(shx(now, cash, TR), 2), round(shx(now, cash, TE), 2))
    rows = [row("지수 보유", hold, hold, True), row("단기 이자만", cash, hold, True), row("지금 운영", now, hold, True)]
    for nm, g in (("앞 기간 샤프 최고", a), ("앞 기간 수익 최고", b), ("(참고) 전체 기간 샤프 최고", c)):
        z = q.iloc[GRID.index(g)]
        rows.append(row(f"{nm}: {g[0]}, 최대 {g[1]:.0%}, {g[2]}", Z[g], hold, True))
        print(nm, g, "| 앞 샤프", round(z.tr_s, 2), "뒤 샤프", round(z.te_s, 2), "뒤 순위(샤프)", int(q.te_s.rank(ascending=False)[GRID.index(g)]), "뒤 순위(수익)", int(q.te_c.rank(ascending=False)[GRID.index(g)]), "/ 168 | 평균 주식 비중", {KN[k]: round(float(R[k]["w", g].mean()), 2) for k in R}, "| 지금 운영 대비 t", round(FR.tt(mo(Z[g]) - mo(now)), 1))
    print(pd.DataFrame(rows).to_string(index=False))
    print("앞뒤 순위 상관: 샤프", round(q.tr_s.rank().corr(q.te_s.rank()), 2), "수익", round(q.tr_c.rank().corr(q.te_c.rank()), 2), "| 168개 중 뒤 기간에 지수 보유보다 수익 높은 것", int((q.te_c > FR.met(hold.loc[TE[0]:TE[1]])[0]).sum()), "샤프 높은 것", int((q.te_s > shx(hold, cash, TE)).sum()))
    q[["분할", "최대", "매도"]] = pd.DataFrame(q.g.tolist())
    for x in ("분할", "최대", "매도"):
        print(q.groupby(x, sort=False)[["tr_c", "tr_d", "tr_s", "te_c", "te_d", "te_s"]].mean().round(3).to_string())
    print("\n시장마다 따로 (앞 기간 그 시장 샤프 최고)")
    rows, own = [], {}
    for k in R:
        h, cs = R[k]["hold"].loc[:end], R[k]["cash"].loc[:end]
        g = max(GRID, key=lambda g: shx(R[k]["2", g].loc[:end], cs, TR))
        own[k] = R[k]["2", g]
        rows += [row(f"{KN[k]} 지수 보유", h, h, True), row(f"{KN[k]} 공통 {a[0]} {a[1]:.0%} {a[2]}", R[k]["2", a].loc[:end], h, True), row(f"{KN[k]} 따로 {g[0]} {g[1]:.0%} {g[2]}", own[k].loc[:end], h, True)]
    rows.append(row("세 시장 (따로 고른 것)", FR.account(own).loc[:end], hold, True))
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n보조: 놀고 있는 돈을 지수에 (앞 기간 샤프 최고로 고름)")
    I = {g: acct(("2지수", g)) for g in GRID if g[1] in (.1, .2, .5)}
    g = max(I, key=lambda g: shx(I[g], cash, TR))
    print(pd.DataFrame([row(f"{g[0]} {g[1]:.0%} {g[2]}", I[g], hold, True)]).to_string(index=False), "| 뒤 기간 지수보다 수익 높은 것", sum(FR.met(I[x].loc["2016":])[0] > FR.met(hold.loc["2016":])[0] for x in I), "/", len(I))
    ev = pd.concat([R[k]["ev"] for k in R])
    print("\n진단: 200주선에 처음 닿은 뒤")
    for k in (*R, "전체"):
        e = ev if k == "전체" else ev[ev.k == k]
        for p, lo, hi in (("전체", "2005", "2027"), ("~2015", "2005", "2016"), ("2016~", "2016", "2027")):
            x = e[(e.d >= lo) & (e.d < hi)]
            print(KN.get(k, k), p, f"{len(x)}번 ({x.d.dt.to_period('Q').nunique()}개 분기)", " ".join(f"| {n} 평균 {x[n].mean() * 100:+.0f}% 중앙값 {x[n].median() * 100:+.0f}% 지수 대비 {x[n + '초과'].mean() * 100:+.0f}%p 이긴 비율 {(x[n + '초과'].dropna() > 0).mean() * 100:.0f}%" for n in ("1년", "3년") if x[n].notna().any()))
    pickle.dump({"q": q, "a": a, "b": b, "c": c, "now": now, "hold": hold, "1A": acct("1A"), "1B": acct("1B"), "2": Z[a]}, open(bt3.OUT / "top10_sum.pkl", "wb"))
    y = pd.concat([hold, now, acct("1A"), acct("1B"), Z[a]], axis=1)
    print("\n해마다 % (지수 보유/지금 운영/1A/1B/2)", {int(u): "/".join(f"{((1 + v.iloc[:, j]).prod() - 1) * 100:.0f}" for j in range(5)) for u, v in y.groupby(y.index.year)})


def robust(k):
    """결과를 본 뒤의 확인: 고른 두 설정이 우연인지. 시작 달을 늦춤 / 가장 많이 번 종목 빼기 / 체결·비용·이평선 길이 / 한 회사 비중별"""
    S = LE.index_rules()
    idx = S[k].index
    A, csh, fee = pickle.load(open(bt3.OUT / f"top10_arr_{k}.pkl", "rb")), cash_of(k, idx), FEE[k]
    G = {"샤프": ("4번 0~-30% 1:2:3:4", .1, "+100%"), "수익": ("한 번에", 1.0, "10위 밖이면")}
    out = {}
    cut = lambda a: {x: (v[a:] if isinstance(v, (np.ndarray, pd.DatetimeIndex)) else v) for x, v in A.items()}
    for g0, g in G.items():
        lg = []
        r, _ = touch(A, k, *g, csh, fee, log=lg)
        out[g0, "그대로"], out[g0, "거래"] = krw(k, S, r), lg
        for m in range(1, 25):                                  # 시작을 1~24달 늦춤 (그 전은 이자)
            a = idx.searchsorted(pd.Timestamp("2005-06-01") + pd.DateOffset(months=m))
            out[g0, "시작", m] = krw(k, S, np.r_[csh[:a], touch(cut(a), k, *g, csh[a:], fee)[0]])
        for j, c in enumerate(A["cols"]):                       # 종목 하나씩 빼기
            if any(x[1] == c for x in lg):
                B = dict(A, mem=A["mem"].copy())
                B["mem"][:, j] = False
                out[g0, "빼기", c] = krw(k, S, touch(B, k, *g, csh, fee)[0])
        out[g0, "다음날 종가"] = krw(k, S, touch(A, k, *g, csh, fee, fill="next")[0])
        out[g0, "비용 2배"] = krw(k, S, touch(A, k, *g, csh, fee * 2)[0])
        for n in (150, 250):
            out[g0, f"{n}주선"] = krw(k, S, touch(market(k, idx, ma=n), k, *g, csh, fee)[0])
        out[g0, "주식수B"] = krw(k, S, touch(market(k, idx, "B"), k, *g, csh, fee)[0]) if k != "US" else out[g0, "그대로"]
    # 방법 1: 종목 하나씩 빼기 (빠진 자리는 나머지로)
    for j, c in enumerate(A["cols"]):
        if A["mem"][:, j].any():
            B = dict(A, mem=A["mem"].copy())
            B["mem"][:, j] = False
            out["방법1", "빼기", c] = krw(k, S, equal10(B, fee)[0])
    pickle.dump(out, open(bt3.OUT / f"top10_rob_{k}.pkl", "wb"))
    print(k, "끝")


def rsum():
    pd.set_option("display.width", 300)
    R = {k: pickle.load(open(bt3.OUT / f"top10_rob_{k}.pkl", "rb")) for k in KN}
    M = {k: pickle.load(open(FILE(k), "rb")) for k in KN}
    end = min(M[k]["now"].index[-1] for k in KN)
    nm = B3.kr_meta()["name"]
    hold = FR.account({k: M[k]["hold"] for k in M}).loc[:end]
    ac = lambda key: FR.account({k: R[k][key] for k in R}).loc[:end]
    for g in ("샤프", "수익"):
        print("\n=====", g, "최고 설정")
        print(pd.DataFrame([row(x, ac((g, x)), hold, True) for x in ("그대로", "다음날 종가", "비용 2배", "150주선", "250주선", "주식수B")]).to_string(index=False))
        z = pd.DataFrame([FR.met(ac((g, "시작", m)).loc["2007-07":]) for m in range(1, 25)])
        b = FR.met(ac((g, "그대로")).loc["2007-07":])
        print("시작을 1~24달 늦추면 (2007-07~ 연수익): 그대로", f3(b), "| 늦춘 24가지 최저/중앙/최고", *(round(float(x) * 100, 1) for x in z[0].quantile([0, .5, 1])), "| 최대 낙폭 중앙", round(z[1].median() * 100), "| 지수 보유", f3(FR.met(hold.loc["2007-07":])))
        for k in R:
            h = M[k]["hold"].loc[:end]
            v = pd.DataFrame([FR.met(R[k][g, "시작", m].loc["2007-07":end]) for m in range(1, 25)])
            q = {c[2]: FR.met(r.loc[:end])[0] * 100 for c, r in R[k].items() if c[0] == g and c[1] == "빼기"}
            w = sorted(q.items(), key=lambda x: x[1])[:4]
            print(KN[k], "| 전체", f3(FR.met(R[k][g, "그대로"].loc[:end])), "지수", f3(FR.met(h)), "| 시작 24가지 (2007-07~)", *(round(float(x) * 100, 1) for x in v[0].quantile([0, .5, 1])), "지수", round(FR.met(h.loc["2007-07":])[0] * 100, 1), "| 하나 빼면 연수익", {(c if k == "US" else nm[c]): round(x, 1) for c, x in w}, "거래", len(R[k][g, "거래"]))
            if g == "수익":
                print("   ", " / ".join(f"{a.date()} {c if k == 'US' else nm[c]} {t}" + (f" {p:+.0%}" if p == p else f" 비중 {e:.0%}") for a, c, t, _, e, p in R[k][g, "거래"] if e > .2 or p == p))
    g = ("4번 0~-30% 1:2:3:4", .1, "+100%")                     # 같은 평균 주식 비중으로 지수 + 이자만 든 것
    w = {k: float(M[k]["w", g].mean()) for k in M}
    mix = FR.account({k: w[k] * M[k]["hold"] + (1 - w[k]) * M[k]["cash"] for k in M}).loc[:end]
    dyn = FR.account({k: M[k]["w", g].shift(1).fillna(0) * M[k]["hold"] + (1 - M[k]["w", g].shift(1).fillna(0)) * M[k]["cash"] for k in M}).loc[:end]
    m2 = ac(("샤프", "그대로"))
    print("\n===== 샤프 최고 설정과 같은 주식 비중의 지수+이자", {KN[k]: round(x, 2) for k, x in w.items()})
    print(pd.DataFrame([row("방법 2", m2, mix, True), row("같은 평균 비중을 늘", mix, mix, True), row("날마다 방법 2와 같은 비중", dyn, mix, True)]).to_string(index=False), "| 방법 2 - 같은 비중(날마다) t", round(FR.tt(mo(m2) - mo(dyn)), 1))
    for y in (2006, 2008, 2010, 2015, 2020, 2022, 2026):
        print(y, "연말 주식 비중", {KN[k]: round(float(M[k]["w", g].loc[:str(y)].iloc[-1]), 2) for k in M}, end=" ")
    print("\n===== 방법 1: 종목 하나씩 빼면 (연수익 %)")
    for k in R:
        q = {c[2]: FR.met(r.loc[:end])[0] * 100 for c, r in R[k].items() if c[0] == "방법1"}
        w = sorted(q.items(), key=lambda x: x[1])
        print(KN[k], "그대로", round(FR.met(M[k]["1B"].loc[:end])[0] * 100, 1), "지수", round(FR.met(M[k]["hold"].loc[:end])[0] * 100, 1), {(c if k == "US" else nm[c]): round(x, 1) for c, x in w[:4] + w[-2:]})


if __name__ == "__main__":
    if sys.argv[1] == "rob":
        sys.exit(robust(sys.argv[2]))
    {"sum": total, "rsum": rsum, "data": data, "test": tests}.get(sys.argv[1], lambda: one(sys.argv[1]))()
