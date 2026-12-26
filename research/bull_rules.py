"""상승장에 기대수익을 높이는 방법: 시총 상위 10종목 / 지수 레버리지 / 추천안. 전체 규칙 계좌 (2026-12-26 사용자 요청)
python research/bull_rules.py US|KS|KQ  (동시에 돌려도 됨) ; python research/bull_rules.py sum ; python research/bull_rules.py old

===== 결과 전에 고정 =====
계좌 = live_engine 의 지금 운영(v6.5): 세 칸 1/3, 1월 재조정, 칸별 지수 규칙(대피·VIX·고물가·달력·홀수해 2배), 한국 개별주, 미국 개별주 없음(참고용).
바꾸는 날 = 그 시장 지수의 전날 종가가 200일선·50일선 위(상승장)이고 고물가 기간이 아니며 그 칸이 지수를 들고 있는 날(w>0).
 조정장·하락장·쉬는 기간은 지금 규칙 그대로. 코스피 짝수해 1~9월 절반 규칙(w)도 그대로 두고 그 지수 몫만 바꾼다. 코스닥은 달력 보유 기간 안에서만.
계산을 먼저 고친 것: 미국 2배 수익에 빌리는 이자가 없었음. 실제 SSO 2006~ 연 15.0% vs 이전 계산 17.5%, 이자(3개월 국채+0.4%)와 보수 0.9%를 넣으면 15.3%.
 한국 2배는 실제 ETF 가 2×1배 ETF 보다 연 0.3(코스피)·1.1%p(코스닥) 낮아, 지금 계산(연 1% 뺌)을 그대로 씀. 기준 계좌와 모든 방법에 똑같이 적용.

방법 (모두 전날까지의 자료로 판정)
 1) 시총 상위 10 (topcap_data.py. 분기 첫 거래일에 전날 시총으로 다시 뽑음)
   T1 동일비중 / T2 시총비중, 한 종목 25% 상한 / T3 동일비중 10칸 중 자기 50일선·200일선 위인 종목만, 나머지 칸은 지수 1배 / T4 최근 6개월 상승률 상위 3종목 동일비중(분기마다)
   각각 '1배날만'(지금 2배인 날은 지수 2배 유지) 과 '전부'(2배인 날도 종목으로) = 8가지
 2) 레버리지: L2 상승장이면 늘 2배 / L15 지금 1배인 상승장 날을 1.5배(1배와 2배 반반) / L3 미국은 3배(UPRO), 한국은 2배 (한국엔 3배 상품이 없음)
 3) 추천안
   V1 잔잔한 상승장만 2배: 지수 20일 변동성이 지난 5년 중앙값보다 낮은 상승장 날은 2배, 나머지 날은 지금 규칙
   V2 변동성 맞춤: 배수 = 지난 5년 중앙값 / 20일 변동성 (1~2배, 0.25 단위), 지금 배수보다 낮추지 않음
   V3 홀짝 대신 변동성: 홀수해 2배를 없애고 해와 상관없이 V1 조건인 날만 2배 (조정장은 1배)
   추천 이유(결과 전 생각): 레버리지 손실은 변동성의 제곱에 비례하고, 200일선 위에서는 변동성이 낮은 날이 이어지는 경향이 있음.
 14가지 × (세 칸 모두 / 미국만 / 코스피만 / 코스닥만) = 56개. 많이 보므로 t 기준을 높게 둔다.
합격: 2005~09, 2010~17, 2018~26 세 구간 모두 계좌 연수익과 샤프가 지금 운영보다 높음 + 월 수익 차이 t >= 2.9 (2~2.9 단서).
'수익만 위': 세 구간 모두 연수익은 높지만 샤프는 아닌 것 = 위험을 더 져서 번 것. 규칙 변경 근거가 아니라 위험을 얼마나 질지의 선택으로 보고한다.
버팀 확인(세 구간 모두 수익이 높은 것만): 하루 늦게 / 40일선 / 60일선 / 비용 2배 / 변동성 10일·60일 / 한국 시총 가정 B
따로 떼어 둔 옛 자료(old): 미국 1960~2004, 코스피 1991~2004, 코스닥 1997~2004 의 상승장 날에서 '한 배 더'(지수 수익 - 이자) 의 연 수익과 t,
 V1 조건인 날과 아닌 날로 나눠서. 앞의 결과와 상관없이 그대로 적는다. 시총 10종목은 2005년 전 자료가 없어 못 함.
비용: 지수 ETF 0.1%, 미국 종목 0.15%, 한국 종목 0.3% (바꾼 금액마다). 1배->2배는 팔고 사는 것이라 두 번. 종목 비중은 매일 목표로 맞춘 것으로 단순화.
한계: 세금 없음 (국내 2배 ETF 매매차익은 15.4% 과세, 국내 주식형 1배 ETF 는 비과세라 실제 차이는 더 작음). 한국 과거 시총은 근사값. 한국 종목·지수 배당 제외.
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
NM = {"T1": "시총10 동일비중", "T2": "시총10 시총비중", "T3": "시총10 추세 위만", "T4": "시총10 중 6개월 상위 3", "L2": "늘 2배", "L15": "1.5배", "L3": "3배(한국 2배)", "V1": "잔잔할 때만 2배", "V2": "변동성 맞춤 1~2배", "V3": "홀짝 대신 변동성"}
METHODS = [f"{t}{x}" for t in ("T1", "T2", "T3", "T4") for x in ("", "전부")] + ["L2", "L15", "L3", "V1", "V2", "V3"]
CASES = {"기본": {}, "하루 늦게": {"late": 1}, "40일선": {"ma": 40}, "60일선": {"ma": 60}, "비용 2배": {"cx": 2}, "변동성10": {"vn": 10}, "변동성60": {"vn": 60}, "시총B": {"var": "B"}}
F = lambda k: bt3.OUT / f"bull_rules_{k}.pkl"
label = lambda m: NM[m.replace("전부", "")] + (" (홀수해도)" if "전부" in m else "")


def etf():
    """SPY, 3개월 국채 금리(^IRX), 실제 2·3배 ETF (야후, 배당 반영)"""
    p = TC.BT / "lev_etf.pkl"
    if not p.exists():
        import yfinance as yf
        yf.download(["SSO", "UPRO", "SPY", "^IRX", "122630.KS", "233740.KS", "069500.KS"], start="1960-01-01", auto_adjust=True, progress=False)["Close"].to_pickle(p)
    return pd.read_pickle(p)


def fixed_rules():
    S = LE.index_rules(interest=False)
    s = S["US"]
    e = etf()
    ir = e["SPY"].dropna().reindex(s.index, method="ffill").pct_change().fillna(0)
    rf = (e["^IRX"].dropna() / 100).shift(1).reindex(s.index, method="ffill")
    for n, c in ((2, "i2"), (3, "i3")):
        s[c] = (1 + n * ir - ((n - 1) * (rf + .004) + .009) / 252) * (1 + s["fx"]) - 1
    for k in ("KS", "KQ"):
        S[k]["i3"] = S[k]["i2"]
    return S


def flags(k, idx, ma=50, late=0, vn=20):                  # ma=1 이면 200일선만 (결과 후 확인용)
    """그날보다 앞선 마지막 종가의 (상승장, 잔잔함, 배수)"""
    c = LE.ALLOC[k]
    bull = (c > c.rolling(200, min_periods=150).mean()) & ((c > c.rolling(ma).mean()) if ma > 1 else True)
    c0 = LE.CLOSE[k]
    v = c0.pct_change().rolling(vn).std()
    ratio = (v.rolling(1260, min_periods=500).median() / v).reindex(c.index, method="ffill")
    i = c.index.searchsorted(idx) - 1 - late
    g = lambda x, d: np.where(i >= 0, x.values[np.maximum(i, 0)], d)
    r = np.nan_to_num(g(ratio, 0).astype(float))
    return g(bull, False).astype(bool), r > 1, np.clip(np.floor(r * 4) / 4, 1, 2)


def stocks(k, idx, var="A"):
    """분기마다 뽑은 상위 10종목의 (날짜 × 종목) 비중 4가지와 일별 수익(현지 통화), 지수로 남길 몫"""
    if k == "US":
        P = pickle.load(open(TC.BT / "topcap_US.pkl", "rb"))["tr"]
    else:
        P = pickle.load(open(TC.BT / "topcap_KR.pkl", "rb"))["close"]
    full = P.ffill(limit=60)
    q = pd.Series(idx, idx).groupby(idx.to_period("Q")).first()
    mem = {d: TC.members(k, d, 10, var) for d in q}
    cols = sorted({c for m in mem.values() for c in m.index})
    p = full[cols].reindex(idx.union(full.index)).ffill()
    r = p.reindex(idx).pct_change().fillna(0.0)
    if k != "US":                                            # 가격제한폭을 넘는 날 = 감자·무상증자·분할 재상장 -> 0
        lim = np.where(idx < pd.Timestamp("2015-06-15"), .155, .305)[:, None]
        r = r.where(r.abs().le(lim), 0.0)
    up = ((full[cols] > full[cols].rolling(50).mean()) & (full[cols] > full[cols].rolling(200).mean()))
    up = up.values[np.maximum(full.index.searchsorted(idx) - 1, 0)]
    W = {t: np.zeros((len(idx), len(cols))) for t in ("T1", "T2", "T3", "T4")}
    pos = {c: j for j, c in enumerate(cols)}
    ds = list(q) + [idx[-1] + pd.Timedelta(days=1)]
    for a, b in zip(ds[:-1], ds[1:]):
        lo, hi = idx.searchsorted(a), idx.searchsorted(b)
        m = mem[a]
        j = [pos[c] for c in m.index]
        W["T1"][lo:hi, j] = 1 / len(j)
        w = (m / m.sum()).values.astype(float)
        for _ in range(20):
            over = w > .25
            if not over.any() or np.isclose(w[over], .25).all():
                break
            ex = (w[over] - .25).sum()
            w[over] = .25
            fr = w < .25
            w[fr] += ex * w[fr] / w[fr].sum()
        W["T2"][lo:hi, j] = w
        W["T3"][lo:hi, j] = np.where(up[lo:hi][:, j], .1, 0)
        e = full.index.searchsorted(a) - 1
        mo6 = (full[m.index].iloc[e] / full[m.index].iloc[max(e - 126, 0)] - 1).nlargest(3).index
        W["T4"][lo:hi, [pos[c] for c in mo6]] = 1 / 3
    return W, r.values, mem


_S = {}


def sleeve(k, S, m=None, ma=50, late=0, cx=1, vn=20, var="A"):
    """칸 수익 (지수 부분). m=None 이면 지금 규칙."""
    s = S[k]
    idx, w = s.index, s["w"].values
    n = len(idx)
    X = {1: np.where(s["L"] < 2, 1., 0.), 2: np.where(s["L"] >= 2, 1., 0.), 3: np.zeros(n)}
    stk, sr, sw = np.zeros(n), np.zeros(n), np.zeros(n)
    bull, calm, mult = flags(k, idx, ma, late, vn)
    on = bull & (w > 0) & ~s["hot"].values.astype(bool)
    if m:
        t = m.replace("전부", "")
        one = on & (s["L"].values < 2)
        if t[0] == "T":
            if (k, var) not in _S:
                _S[(k, var)] = stocks(k, idx, var)
            W, r, _ = _S[(k, var)]
            z = on if "전부" in m else one
            A = W[t] * z[:, None]
            g = A.sum(1)
            X[1] = np.where(z, 1 - g, X[1])
            X[2] = np.where(z, 0., X[2])
            stk = g
            sr = ((1 + A @ np.ones(A.shape[1]) * 0 + (A * r).sum(1)) - 1)          # 비중 합이 g 인 종목 묶음의 현지 통화 수익
            sr = sr * (1 + s["fx"].values) + g * s["fx"].values
            B = A * w[:, None]
            sw = np.abs(np.diff(B, axis=0, prepend=B[:1])).sum(1)
        elif t == "L2":
            X[1], X[2] = np.where(on, 0., X[1]), np.where(on, 1., X[2])
        elif t == "O2":                                      # 결과 후: 홀수해만 2배 (코스피용)
            z = on & (idx.year.values % 2 == 1)
            X[1], X[2] = np.where(z, 0., X[1]), np.where(z, 1., X[2])
        elif t == "L15":
            X[1], X[2] = np.where(one, .5, X[1]), np.where(one, .5, X[2])
        elif t == "L3":
            X[1], X[2], X[3] = np.where(on, 0., X[1]), np.where(on, 0., X[2]), np.where(on, 1., 0.)
        elif t == "V1":
            z = on & calm
            X[1], X[2] = np.where(z, 0., X[1]), np.where(z, 1., X[2])
        elif t == "V2":
            z = np.where(on, np.maximum(mult, s["L"].values), s["L"].values) - 1
            X[1], X[2] = 1 - z, z
        elif t == "V3":
            z = on & calm
            X[1], X[2] = np.where(z, 0., 1.), np.where(z, 1., 0.)
    ret = w * (X[1] * s["i"].values + X[2] * s["i2"].values + X[3] * s["i3"].values + sr) + (1 - w) * s["off"].values
    c = sum(np.abs(np.diff(X[j] * w, prepend=X[j][0] * w[0])) for j in X) * .001 + sw * (.0015 if k == "US" else .003)
    lev = w * (X[1] + 2 * X[2] + 3 * X[3] + stk)
    return pd.Series(ret - c * cx, idx), {"on": on, "calm": calm & on, "lev": lev, "turn": float(c.sum())}


def full(k, base, t):
    return base if t is None else LE.sim(k, t, base)[0]


def one(k):
    S = fixed_rules()
    t = None if k == "US" else LE.pick(k)
    old, _ = LE.sim(k, t, FR.sleeve(LE.index_rules(interest=False), k)) if t is not None else (FR.sleeve(LE.index_rules(interest=False), k), 0)
    out = {"old": old, "info": {}}
    now, i0 = sleeve(k, S)
    chk, _ = sleeve(k, {**S, k: S[k].assign(i=S[k]["i"])}, cx=0)
    ref = FR.sleeve(S, k) + (S[k]["w"] * S[k]["L"]).diff().abs().fillna(0) * .001
    assert (chk - ref).abs().max() < 1e-12, "비용 빼기 전 기준 칸이 full_rules 와 다름"
    st = LE.stage(LE.ALLOC[k])
    j = LE.ALLOC[k].index.searchsorted(S[k].index) - 1
    assert set(st.values[j[i0["on"]]]) == {"상승장"}
    out["now", "idx"], out["now"] = now, full(k, now, t)
    for cx in (2,):
        out["now", "비용 2배"] = full(k, sleeve(k, S, cx=cx)[0], t)
    for m in METHODS:
        for cs, o in CASES.items():
            if (cs.startswith("변동성") and m[0] != "V") or (cs == "시총B" and (m[0] != "T" or k == "US")):
                continue
            r, inf = sleeve(k, S, m, **o)
            out[m, cs] = full(k, r, t)
            if cs == "기본":
                out[m, "idx"] = r
                out["info"][m] = {"turn": round(inf["turn"] * 100, 1), "lev": round(float(inf["lev"][inf["on"]].mean()), 2)}
                assert np.allclose(r.values[~inf["on"]][1:], now.values[~inf["on"]][1:], atol=.0061) or m == "V3"
    a = pd.Series(i0["on"], S[k].index).loc["2005-06-01":]
    out["days"] = {"상승장 날": round(float(a.mean()), 3), "그중 지금 1배": round(float((S[k]["L"] < 2)[a[a].index].mean()), 2), "그중 잔잔": round(float(pd.Series(i0["calm"], S[k].index)[a[a].index].mean()), 2)}
    pickle.dump(out, open(F(k), "wb"))
    print(k, "검사 통과", out["days"])


def total():
    R = {k: pickle.load(open(F(k), "rb")) for k in ("US", "KS", "KQ")}
    met = lambda r, a="2005", b="2026": FR.met(r.loc[a:b])
    f = lambda x: "{:.1f}%({:.0f}) {:.2f}".format(x[0] * 100, x[1] * 100, x[2])
    mo = lambda r: (1 + r).resample("ME").prod() - 1
    now = FR.account({k: R[k]["now"] for k in R})
    now2 = FR.account({k: R[k]["now", "비용 2배"] for k in R})
    rows = [{"방법": "지금 운영 (이자 넣기 전, 이전 발표)", **{p: f(met(FR.account({k: R[k]["old"] for k in R}), a, b)) for p, a, b in P3}, "전체": f(met(FR.account({k: R[k]["old"] for k in R})))},
            {"방법": "지금 운영 (이자 넣음) = 기준", **{p: f(met(now, a, b)) for p, a, b in P3}, "전체": f(met(now))}]
    keep = {}
    for w, ks in (("세 칸", ("US", "KS", "KQ")), ("미국만", ("US",)), ("코스피만", ("KS",)), ("코스닥만", ("KQ",))):
        for m in METHODS:
            r = FR.account({k: R[k][m, "기본"] if k in ks else R[k]["now"] for k in R})
            x, y = [met(r, a, b) for _, a, b in P3], [met(now, a, b) for _, a, b in P3]
            cg, sh = [u[0] > v[0] for u, v in zip(x, y)], [u[2] > v[2] for u, v in zip(x, y)]
            t = FR.tt(mo(r) - mo(now))
            v = ("합격" if t >= 2.9 else "단서" if t >= 2 else "둘 다 위, 약함") if all(cg) and all(sh) else "수익만 위" if all(cg) else "-"
            rob = ""
            if all(cg):
                for cs in list(CASES)[1:]:
                    if not any((m, cs) in R[k] for k in ks):
                        continue
                    z = met(FR.account({k: R[k].get((m, cs), R[k][m, "기본"]) if k in ks else (R[k]["now", "비용 2배"] if cs == "비용 2배" else R[k]["now"]) for k in R}))
                    b = met(now2 if cs == "비용 2배" else now)
                    rob += cs + ("O " if z[0] > b[0] and z[2] > b[2] else "수익만 " if z[0] > b[0] else "X ")
            keep[w, m] = r
            rows.append({"방법": f"{w} {label(m)}", **{p: f(u) for (p, _, _), u in zip(P3, x)}, "전체": f(met(r)), "t": round(t, 1), "수익": "".join("O" if c else "X" for c in cg), "샤프": "".join("O" if c else "X" for c in sh), "판정": v, "버팀": rob})
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 120)
    d = pd.DataFrame(rows).fillna("")
    print(d.to_string(index=False))
    for k in R:
        print(k, R[k]["days"], R[k]["info"])
    pickle.dump({"now": now, "acct": keep}, open(bt3.OUT / "bull_rules_acct.pkl", "wb"))
    d.to_csv(bt3.OUT / "bull_rules.csv", index=False, encoding="utf-8-sig")


def old():
    """따로 떼어 둔 옛 자료: 상승장 날의 '한 배 더' = 지수 수익 - 이자 - 보수 0.5%"""
    irx = etf()["^IRX"].dropna() / 100
    kr = pd.Series({1990: .13, 1998: .13, 1999: .05, 2001: .045, 2003: .04})                 # 한국 콜금리 어림
    for k, nm, a, div in (("US", "미국", "1960", .03), ("KS", "코스피", "1991", 0.), ("KQ", "코스닥", "1997-06", 0.)):
        c = LE.CLOSE[k]
        r = c.pct_change()
        idx = r.loc[a:"2026"].index
        # flags 는 ALLOC(SPY 1993~)을 쓰므로 옛 자료용으로 지수 종가에서 다시 계산
        b = ((c > c.rolling(200).mean()) & (c > c.rolling(50).mean())).shift(1).reindex(idx).fillna(False).astype(bool)
        v = r.rolling(20).std()
        calm = (v < v.rolling(1260, min_periods=500).median()).shift(1).reindex(idx).fillna(False).astype(bool)
        rf = irx.shift(1).reindex(idx, method="ffill") if k == "US" else pd.Series([kr.loc[:d.year].iloc[-1] for d in idx], idx) * (idx < "2005")
        x = r.reindex(idx) + div / 252 - (rf + .005) / 252
        for p, lo, hi in (("~2004", a, "2004"), ("2005~", "2005", "2026")):
            q = pd.DataFrame({"x": x, "b": b, "c": calm, "odd": idx.year % 2 == 1}, index=idx).loc[lo:hi]
            g = lambda z: f"{z.x.mean() * 25200:+.1f}% (t {z.x.mean() / z.x.std() * np.sqrt(len(z)):.1f}, 변동성 {z.x.std() * 1587:.0f}%, {len(z)}일)" if len(z) > 60 else "-"
            B = q[q.b]
            print(nm, p, "| 상승장", g(B), "| 잔잔한 날", g(B[B.c]), "| 아닌 날", g(B[~B.c]), "| 홀수해", g(B[B.odd]), "| 짝수해", g(B[~B.odd]), "| 상승장 아님", g(q[~q.b]))


def post():
    """결과를 본 뒤의 확인 (채택 근거로 쓰지 않음): 비용이 없다면 / 50일선을 빼고 200일선 위에 있는 동안 계속 유지하면 / 시총 10종목 자체의 성과"""
    S = fixed_rules()
    T = {k: None if k == "US" else LE.pick(k) for k in S}
    base = {k: full(k, sleeve(k, S)[0], T[k]) for k in S}
    base0 = {k: full(k, sleeve(k, S, cx=0)[0], T[k]) for k in S}
    f = lambda x: "{:.1f}%({:.0f}) {:.2f}".format(x[0] * 100, x[1] * 100, x[2])
    mo = lambda r: (1 + r).resample("ME").prod() - 1
    rows = []
    for w, ks in (("세 칸", tuple(S)), ("미국만", ("US",)), ("코스피만", ("KS",)), ("코스닥만", ("KQ",))):
        for m in ("T1", "T2", "T3", "T4", "L2", "L15", "L3", "V1", "O2"):
            if m == "O2" and w != "코스피만":
                continue
            for nm, o, b in (("상승장, 비용 0", {"cx": 0}, base0), ("200일선 위 내내", {"ma": 1}, base), ("200일선 위 내내, 비용 0", {"ma": 1, "cx": 0}, base0)):
                r = FR.account({k: full(k, sleeve(k, S, m, **o)[0], T[k]) if k in ks else b[k] for k in S})
                n = FR.account(b)
                x, y = [FR.met(r.loc[a:e]) for _, a, e in P3], [FR.met(n.loc[a:e]) for _, a, e in P3]
                rows.append({"방법": f"{w} {NM.get(m, '홀수해 2배')}", "경우": nm, **{p: f(u) for (p, _, _), u in zip(P3, x)}, "전체": f(FR.met(r)), "기준": f(FR.met(n)), "t": round(FR.tt(mo(r) - mo(n)), 1),
                             "수익": "".join("OX"[u[0] <= v[0]] for u, v in zip(x, y)), "샤프": "".join("OX"[u[2] <= v[2]] for u, v in zip(x, y))})
    pd.set_option("display.width", 300)
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n시총 10종목을 국면·비용 상관없이 계속 들고 있었다면 (현지 통화, 분기 교체, 지수와 비교)")
    for k in S:
        idx = S[k].index
        W, r, _ = stocks(k, idx)
        i = (1 + S[k]["i"]) / (1 + S[k]["fx"]) - 1
        b = pd.Series(flags(k, idx)[0], idx)
        for nm, z in (("지수", i), *[(NM[t], pd.Series((W[t] * r).sum(1) + (1 - W[t].sum(1)) * i.values, idx)) for t in W]):
            ann = lambda q: q.mean() * 25200
            d = (z - i)[b]
            print(k, f"{nm:16s}", {p: f(FR.met(z.loc[a:e])) for p, a, e in P3 + [("전체", "2005", "2026")]}, "| 상승장 날 지수보다 연", f"{ann(d):+.1f}%p", f"t {d.mean() / d.std() * np.sqrt(len(d)):.1f}" if nm != "지수" else "")


def old2():
    """결과 후 확인: 200일선 위에 있는 동안 배수별 성과 (아래에서는 단기국채). 1960~2004 는 규칙을 고르는 데 쓰지 않은 기간. 지수만, 현지 통화, 배당 미국 연 3%, 비용 0.1%"""
    irx = etf()["^IRX"].dropna() / 100
    kr = pd.Series({1990: .13, 1998: .13, 1999: .05, 2001: .045, 2003: .04})
    f = lambda x: "{:.1f}%({:.0f}) {:.2f}".format(x[0] * 100, x[1] * 100, x[2])
    for k, nm, a, div in (("US", "미국", "1960", .03), ("KS", "코스피", "1991", 0.)):
        c = LE.CLOSE[k]
        r = c.pct_change()
        idx = r.loc[a:].index
        ab = (c > c.rolling(200).mean()).shift(1).reindex(idx).fillna(False).values.astype(bool)
        bl = ab & (c > c.rolling(50).mean()).shift(1).reindex(idx).fillna(False).values.astype(bool)
        rf = irx.shift(1).reindex(idx, method="ffill") if k == "US" else pd.Series([kr.loc[:d.year].iloc[-1] for d in idx], idx).where(idx < "2005", .025)
        x = r.reindex(idx).fillna(0) + div / 252
        odd = idx.year % 2 == 1
        L = {"늘 1배": np.where(ab, 1, 0), "홀수해 2배 (지금)": np.where(ab, 1 + odd, 0), "늘 1.5배": np.where(ab, 1.5, 0), "늘 2배": np.where(ab, 2, 0), "늘 3배": np.where(ab, 3, 0), "상승장만 2배": np.where(bl, 2, np.where(ab, 1, 0))}
        per = [("1960~79", "1960", "1979"), ("1980~04", "1980", "2004"), ("2005~26", "2005", "2026")] if k == "US" else [("1991~04", "1991", "2004"), ("2005~26", "2005", "2026")]
        for n, l in L.items():
            l = pd.Series(l, idx).astype(float)
            q = l * x - (l - 1).clip(lower=0) * (rf + .004) / 252 - (l > 1) * .009 / 252 + (l == 0) * rf / 252
            etf_w = np.select([l == 0, l == 1, l == 1.5, l == 2, l == 3], [0, 1, 2, 3, 4])
            q = q - pd.Series(etf_w, idx).diff().fillna(0).ne(0) * np.where((l > 0) & (l.shift(1) > 0), .002, .001)
            print(nm, f"{n:14s}", {p: f(FR.met(q.loc[u:v])) for p, u, v in per})


if __name__ == "__main__":
    {"sum": total, "old": old, "old2": old2, "post": post}.get(sys.argv[1], lambda: one(sys.argv[1]))()
