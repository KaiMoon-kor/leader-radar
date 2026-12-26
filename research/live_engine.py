"""지금 규칙(config.py, playbook.py, report.action)을 그대로 부르는 계좌 엔진 (2026-12-26). python research/live_engine.py -> 자동 검사 + 계좌

full_rules.rules / live_trades 가 이 파일을 쓴다. 이전 계산에서 실제 운영과 달랐던 것을 고침:
 1) 미국 개별주 손익에 원/달러 환율이 없었음  2) 코스피 위험 등급이 월말 값이었음 (실제는 매일), 등급 없는 종목을 뺐음 (실제는 둠)
 3) 200일선을 2005-06 부터 다시 계산해 첫 150일이 무조건 대피였음  4) 코스피 200일선 아래 리스크 절반을 매수 당일 종가로 판정했음 (하루 앞을 봄)
 5) 지수를 팔아 개별주를 사고 되돌리는 비용이 없었음 (한 번에 0.1%)  6) 코스닥 보유 기간을 신호 다음 날로도 확인
 7) 미국 2배 수익에 빌리는 이자가 없었음 (2026-12-26 두 번째 정정). 3개월 국채 금리 + 0.4%, 보수 0.9% 를 뺌. 실제 SSO 와 해마다 비교해 검사.
    한국 2배는 실제 ETF 와 차이가 작아(2×1배 ETF 보다 연 0.3~1.1%p 낮음) 그대로 연 1% 만 뺌
매수 여부는 규칙을 옮겨 적지 않고 신호마다 report.action() 을 부른다. 검사가 하나라도 틀리면 멈춘다.
남은 한계: 미국은 상장폐지 종목 없음, 시가총액 하한은 과거 자료가 없어 못 넣음, 한국 계좌를 칸별로 따로 1% 적용, 세금 전.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
with contextlib.redirect_stdout(io.StringIO()):
    import full_rules as FR
    import improve_rules as IR
    import bt3
    import bt3_data as B3
    import config as C
    import data as DATA
    import playbook as PB
    import report as RP
    import reval as V
    import risk_model as RM
    from backtest import COST
    from beat_index import met

F, K, D = IR.F, IR.K, IR.D
IX = B3.indices()
PX = {"US": B3.us_full(), "KR": B3.kr_full()}
META = B3.kr_meta()["market"]
CLOSE = {k: IX[n]["Close"].astype(float).dropna() for k, n in (("US", "GSPC"), ("KS", "KOSPI"), ("KQ", "KOSDAQ"))}
ALLOC = {"US": D.BP.index_tr("US").dropna(), "KS": CLOSE["KS"], "KQ": CLOSE["KQ"]}   # 지수 배분 판정에 쓰는 지수 (미국 SPY)
FACT = {}


def check(name, ok, info=""):
    print("검사", "통과" if ok else "실패", "|", name, info, flush=True)
    if not ok:
        raise SystemExit(f"자동 검사 실패: {name} {info}")


def stage(c):
    """상승장 = 200일선·50일선 위 / 조정 = 200일선 위·50일선 아래 / 하락장 = 200일선 아래"""
    m2, m5 = c.rolling(200, min_periods=150).mean(), c.rolling(50).mean()
    return pd.Series(np.where(c > m2, np.where(c > m5, "상승장", "조정"), "하락장"), c.index).where(m2.notna())


def etf():
    """SPY, 3개월 국채 금리(^IRX), 실제 2·3배 ETF (야후, 배당 반영). 지수 자료보다 오래됐으면 다시 받음"""
    p = B3.BT / "lev_etf.pkl"
    if p.exists():
        d = pd.read_pickle(p)
        if d["SPY"].dropna().index[-1] >= ALLOC["US"].index[-1]:
            return d
    import yfinance as yf
    d = yf.download(["SSO", "UPRO", "SPY", "^IRX", "122630.KS", "233740.KS", "069500.KS"], start="1960-01-01", auto_adjust=True, progress=False)["Close"]
    d.to_pickle(p)
    return d


def us_lev(n, idx, fx):
    """미국 지수 n배 ETF 의 원화 일별 수익: 빌린 (n-1)배에 전날 3개월 국채 금리 + 0.4%, 보수 연 0.9%"""
    e = etf()
    r = ALLOC["US"].reindex(idx, method="ffill").pct_change().fillna(0)
    rf = (e["^IRX"].dropna() / 100).shift(1).reindex(idx, method="ffill")
    return (1 + n * r - ((n - 1) * (rf + .004) + .009) / 252) * (1 + fx) - 1


def index_rules(interest=True):
    """칸별 {w 지수 비중, L 배수, i 1배 수익, i2 2배 수익, off 나머지 자산 수익, fx, hot}"""
    S = {}
    for k, m in (("US", "US"), ("KS", "KR")):
        cal, risk, sh, _, vix, v3, r2, tb, hot, th, _ = IR.raw(m)
        above = (stage(ALLOC[k]).reindex(cal, method="ffill").shift(1) != "하락장").values
        yr, mo = cal.year.values, cal.month.values
        u = k == "US"
        use = dict(a=True, b=True, c=not u, d=False, e=u, f=u and PB.US_ODD_2X, g=False)
        w, L = F.engine(above, vix.values, v3.values, np.asarray(th).astype(bool), yr, mo, use)
        if not u:
            w = np.where((yr % 2 == 0) & (mo <= 9), w * .5, w)
        fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0).values if u else 0.0
        S[k] = pd.DataFrame({"w": np.where(hot, 0., w), "L": np.where(hot, 1., L), "i": np.asarray(risk), "i2": np.asarray(r2), "off": np.where(hot, tb, sh), "fx": fr, "hot": hot}, index=cal)
    if interest:
        S["US"]["i2"] = us_lev(2, S["US"].index, S["US"]["fx"])
    cal = K.cal
    w = np.array([float(PB.kosdaq_hold(x)) for x in cal])
    L = np.where((w > 0) & (cal.year.values % 2 == 1), 2., 1.)
    S["KQ"] = pd.DataFrame({"w": w, "L": L, "i": np.asarray(K.ir), "i2": np.asarray(K.lev2), "off": np.asarray(K.shelter), "fx": 0., "hot": False}, index=cal).loc["2005-06-01":]
    return S


def daily_grade():
    """risk_model.grades 를 날마다. 거래대금 하한은 reval 과 같은 시대 보정."""
    f = bt3.OUT / "kr_grade_daily.pkl"
    px = PX["KR"]
    last = max(d.index[-1] for d in px.values())
    if f.exists():
        g = pd.read_pickle(f)
        if g.index[-1] == last:
            return g
    c = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32")
    dv = (c * pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float32")).rolling(20, min_periods=15).mean()
    med = dv.median(axis=1).rolling(250, min_periods=20).mean()
    ok = dv.ge(C.KR_MIN_VALUE * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0) & (c.notna().cumsum() >= 253)
    vol = np.log(c / c.shift(1)).clip(-.4, .4).rolling(RM.WINDOW, min_periods=80).std().where(ok)
    g = np.ceil((vol.rank(axis=1, pct=True) * 5).clip(1e-9, 5)).astype("float32")
    g.to_pickle(f)
    return g


def signals(k, us200only=False):
    """reval 의 모든 신호(추세 조건 + RS 80, 매일, 돌파 전·후) 중 report.action() 이 매수라고 한 것."""
    key = (k, us200only)
    if key in FACT:
        return FACT[key]
    m = "US" if k == "US" else "KR"
    if m == "KR" and "grade" not in FACT:
        FACT["grade"] = daily_grade()
    GR = FACT.get("grade")
    t = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
    t = t[t["kind"].isin(["P", "B"])]
    if m == "KR":
        t = t[t["sym"].map(META).eq({"KS": "KOSPI", "KQ": "KOSDAQ"}[k])]
        i, j = GR.index.get_indexer(t["sig_date"]), GR.columns.get_indexer(t["sym"])
        g = np.where((i >= 0) & (j >= 0), GR.values[np.maximum(i, 0), np.maximum(j, 0)], np.nan)
        t = t.assign(grade=np.nan_to_num(g, nan=0).astype(int))
    else:
        t = t.assign(grade=0)
    c = CLOSE["US"]
    gate = pd.DataFrame({"above200": c > c.rolling(200).mean(), "above50": c > c.rolling(50).mean()})
    ref, bull = C.REF_ONLY, C.US_BUY_ONLY_BULL
    C.REF_ONLY = {"US": False, "KR": False}                 # 미국을 실제로 샀다면
    C.US_BUY_ONLY_BULL = bull and not us200only
    try:
        buy = {d: DATA.us_buy_ok({a: bool(b) for a, b in r.items()}) for d, r in zip(gate.index, gate.to_dict("records"))}
        hold = {d: PB.kosdaq_hold(PB.next_day(d, "KR")) for d in t["sig_date"].unique()}
        act = []
        for r in t.itertuples():
            st = "피벗 근접" if r.kind == "P" else "돌파" if r.vol_ok else "돌파(거래량 약함)"
            row = {"market": m, "state": st, "rr": r.rr, "grade": "C" if r.gradeC else "B", "contractions": [r.lc], "cz": r.cz,
                   "board": k if m == "KR" else None, "risk_grade": r.grade}
            act.append(RP.action(row, {"US": buy.get(r.sig_date, False), "KR": True}, hold[r.sig_date]))
    finally:
        C.REF_ONLY, C.US_BUY_ONLY_BULL = ref, bull
    t = t.assign(act=act)
    t = t[t["act"].isin(RP.TRADE)]
    if k == "KQ":                                            # 4월 말 신호는 4월 안에 체결된 것만
        t = t[[PB.kosdaq_hold(x) for x in t["entry_date"]]]
    ab = stage(CLOSE["KS"]) != "하락장"
    t = t.assign(st=stage(CLOSE[k]).reindex(t["sig_date"], method="ffill").values,
                 half=(~ab.reindex(t["sig_date"], method="ffill").values.astype(bool)) if m == "KR" else False,
                 R=t["ret_E5"] / t["stop_pct"])
    FACT[key] = t
    return t


def pick(k, stage_only=None):
    """살 거래 표. stage_only: None = 지금 규칙 / True = 상승장만 / False = 국면 제한 없음 (비교용. 미국은 200일선 위)"""
    t = signals(k, us200only=k == "US" and stage_only is False)
    if stage_only:
        t = t[t["st"] == "상승장"]
    t = V.seq(t, "E5")
    return t.assign(rk=np.where(t["half"], C.KR_RISK_MULT_BELOW_200, 1.0) * C.RISK_PCT["US" if k == "US" else "KR"])


def sim(k, t, base, fx=None, sw=0.001, delay=0):
    """칸 돈 = base(지수 규칙)로 굴리다가 신호가 나오면 떼어 개별주를 사고, 팔면 되돌린다. fx: 일별 환율 변화 (미국)."""
    m = "US" if k == "US" else "KR"
    cal, ir = base.index, base.values
    lv = np.ones(len(cal)) if fx is None else np.cumprod(1 + np.asarray(fx, float))
    P = {}
    for r in t[t["entry_date"] >= cal[1]].sort_values(["entry_date", "rs"], ascending=[True, False]).itertuples():
        i0, i1 = cal.searchsorted(r.entry_date), cal.searchsorted(r.d_E5)
        if i0 >= len(cal):
            continue
        i1 = min(i1, len(cal) - 1)
        if i1 < i0:
            continue
        v = PX[m][r.sym]["Close"].astype(float).reindex(cal[i0:i1 + 1], method="ffill").values / r.entry_px
        v[-1] = r.x_E5 / r.entry_px * (1 - COST[m])
        P.setdefault(i0, []).append((v * lv[i0:i1 + 1] / lv[i0], r.stop_pct, r.rk))
    cash, op, eqs, n = 1.0, [], np.empty(len(cal)), 0
    for i in range(len(cal)):
        cash *= 1 + ir[i]
        eq = cash + sum(a * v[j] for v, a, j in op)
        for v, sp, rk in P.get(i, []):
            amt = min(eq * rk / sp, eq * C.MAX_POSITION_PCT, cash / (1 + sw))
            if amt < eq * .02 or len(op) >= C.MAX_POSITIONS:
                continue
            cash -= amt * (1 + sw)
            op.append([v, amt, 0])
            n += 1
        nx, h = [], 0.0
        for v, a, j in op:
            if j == len(v) - 1:
                cash += a * v[j] * (1 - sw)
            else:
                h += a * v[j]
                nx.append([v, a, j + 1])
        op = nx
        eqs[i] = cash + h
    e = pd.Series(eqs, cal)
    r = e.pct_change()
    r.iloc[0] = e.iloc[0] - 1
    return r, n


def live(k, S, stage_only=None):
    """칸 수익, 거래 표 건수"""
    t = pick(k, stage_only)
    return sim(k, t, FR.sleeve(S, k), S[k]["fx"].values if k == "US" else None)[0], len(t)


def checks():
    S = index_rules()
    print("자료 끝:", {k: str(v.index[-1].date()) for k, v in CLOSE.items()}, "| 규칙", C.RULE_VERSION)
    for k in S:
        b = FR.sleeve(S, k)
        r, _ = sim(k, pick(k).iloc[:0], b, S[k]["fx"].values if k == "US" else None)
        check(f"거래 0건이면 지수 칸과 같음 ({k})", abs(r - b).max() < 1e-9)
    vx = pd.DataFrame({t: D.px[t] for t in ("^VIX", "^VIX3M")})
    bad, n, days = [], 0, S["KS"].index[200:]
    U = IR.raw("US")
    ths = pd.Series(np.append(np.asarray(U[9])[1:], False).astype(bool), U[0])      # 하루 민 값 -> 원래 날짜로
    for d in sorted(np.random.default_rng(1).choice(len(days), 250, replace=False)):
        for k in S:
            cal = S[k].index
            i = cal.searchsorted(days[d])
            if i < 1 or i >= len(cal):
                continue
            a = {x: ALLOC[x].loc[:cal[i - 1]] for x in ALLOC}
            tg = PB.sleeve_targets(a["US"], a["KS"], a["KQ"], vx.loc[:cal[i - 1]], ths.loc[:cal[i - 1]], None)[k]
            e = 0. if S[k]["hot"].iloc[i] else tg["w"]
            n += 1
            if abs(e - S[k]["w"].iloc[i]) > 1e-6 or (e > 0 and tg["L"] != S[k]["L"].iloc[i]):
                bad.append((k, str(cal[i].date())))
    check("지수 비중이 playbook.sleeve_targets 와 같음", len(bad) <= n * .01, f"{n}건 중 다른 것 {len(bad)} {bad[:5]}")
    e = etf()["SSO"].dropna().pct_change().dropna()
    m = us_lev(2, e.index, 0.0).loc[:ALLOC["US"].index[-1]]
    a = pd.DataFrame({"실제": e.reindex(m.index), "계산": m})
    ann = (np.exp(np.log1p(a).mean() * 252) - 1) * 100
    yr = ((1 + a).groupby(a.index.year).prod() - 1) * 100
    check("미국 2배 계산이 실제 SSO 와 같음 (연 1%p, 해마다 5%p 이내)", abs(ann["실제"] - ann["계산"]) < 1 and (yr["실제"] - yr["계산"]).abs().max() < 5, f"실제 {ann['실제']:.1f}% 계산 {ann['계산']:.1f}% 가장 큰 해 차이 {(yr['실제'] - yr['계산']).abs().max():.1f}%p")
    # 거래가 규칙을 지키는가 (report.action 과 별개로 다시 계산)
    u, s, q = pick("US"), pick("KS"), pick("KQ")
    c = CLOSE["US"]
    check("미국 거래는 모두 상승장 신호", bool(((c > c.rolling(200).mean()) & (c > c.rolling(50).mean())).reindex(u["sig_date"]).all()), f"{len(u)}건")
    check("미국 손익비 3, cz 1.77, 등급 C 없음, RS 80", bool((u["rr"] >= 3).all() and (u["cz"] >= 1.77).all() and not u["gradeC"].any() and (u["rs"] >= 80).all()))
    check("코스피 위험 4·5등급 없음, 수축 8 이하, 등급 C 없음, RS 80", bool((s["grade"] <= 3).all() and (s["lc"] <= 8).all() and not s["gradeC"].any() and (s["rs"] >= 80).all()), f"{len(s)}건")
    hold = lambda x: x.month in (11, 12, 1, 2, 3, 4) and not (x.year % 2 == 0 and x.month <= 9)
    check("코스닥 거래는 모두 보유 기간, 수축 8 이하", bool(all(hold(x) for x in q["entry_date"]) and (q["lc"] <= 8).all() and not q["gradeC"].any()), f"{len(q)}건")
    ab = CLOSE["KS"] > CLOSE["KS"].rolling(200).mean()
    for nm, t in (("코스피", s), ("코스닥", q)):
        t = t[t["sig_date"] >= "2005"]
        check(f"{nm} 1회 위험 (코스피 200일선 아래 절반, 신호일 기준)", bool(np.allclose(np.where(ab.reindex(t["sig_date"], method="ffill").values.astype(bool), .01, .005), t["rk"])))


def expect():
    """거래당 기대값 (config.EV_EST, EXPECT 와 비교용)"""
    for nm, ks in (("미국", ["US"]), ("한국", ["KS", "KQ"])):
        t = pd.concat([pick(k) for k in ks])
        R = t[t["entry_date"] >= "2005"]["R"]
        print("기대값", nm, f"{len(R)}건 평균 {R.mean():+.3f}R 승률 {(R > 0).mean():.2f} PF {R[R > 0].sum() / -R[R <= 0].sum():.2f} 표준편차 {R.std():.1f}")


if __name__ == "__main__":
    checks()
    expect()
    S = index_rules()
    B = {k: FR.sleeve(S, k) for k in S}
    print("칸별 (지수로)", {k: FR.f3(B[k]) for k in B}, "\n칸별 보유", {k: FR.f3(S[k]["i"]) for k in S})
    print("지수만", FR.f3(FR.account(B)), "\n지금 운영", FR.f3(FR.account({**B, **{k: live(k, S)[0] for k in ("KS", "KQ")}})))
