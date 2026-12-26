"""지금 규칙을 요소별로 바꿔 보고 고친 버전을 만든다 (2026-12-24 사용자 요청). python research/improve_rules.py

===== 결과 전에 고정 =====
기준 계좌 = 지금 운영 그대로: 세 칸 1/3 + 1월 재조정 + 칸별 지수 규칙(미국 홀수해 2배 포함, 고물가 규칙) + 한국 개별주 v6.3 (코스피·코스닥, 위험 1~3), 미국 개별주 없음.
한 번에 하나만 바꾸고 언제나 계좌 전체로 비교한다. 내 판단으로 규칙을 미리 빼지 않는다.
채택: 2005-06~09, 2010~17, 2018~26 세 구간 모두에서 바꾼 쪽의 연수익과 샤프가 둘 다 높을 때만. t(2005-06~ 월 차이) >= 2 면 '확실', 아니면 '약한 근거'.
      그렇지 않으면 지금 규칙 유지. 반대로 '빼면' 세 구간 모두 나빠지는 요소는 '꼭 필요' 로 적는다.
채택한 것을 모두 합친 계좌를 다시 계산하고, 규칙을 고를 때 쓴 기간이라 낙관적임을 적는다. 약 40가지를 보므로 우연히 한두 개는 통과할 수 있다.
"""
import pickle

import numpy as np
import pandas as pd

import audit_value as AV
import bt3
import bt3_data as B3
import full_rules as FR
import reval as V
from beat_index import met

MX, D, K = FR.MX, FR.D, FR.K
F = MX.F
P3 = [("05~09", "2005-06-01", "2009"), ("10~17", "2010", "2017"), ("18~26", "2018", "2026")]
BASE = dict(us200=1, usvix=1, thrust=1, us2=1, hot=1, hotkq=0, ks200=1, ksvix=1, ks2nd=1, kshalf=1, ks2x=0, season=1, kqeven=1, kq2=1, kq200=0, shelter="now", reb="Y",
            us="off", ks="g3", kq="g3", risk=.01, cap=8, ksgate=0, kqgate=0, keep2=0, half=1)
_c = {}


def raw(m):
    if m not in _c:
        cal, risk, sh, above, vix, v3, s = MX.setup_full(m)
        _, _, r2, _, tb, _, _, hot = MX.build(m)
        th = F.D4.thrust_series(cal).shift(1).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
        fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
        ief = (1 + D.px["IEF"].reindex(cal).ffill().pct_change().fillna(0)) * (1 + fr) - 1
        _c[m] = cal, risk, sh, above, vix, v3, r2, tb, hot, th, ief
    return _c[m]


def index_rules(o):
    S = {}
    for k, m in (("US", "US"), ("KS", "KR")):
        cal, risk, sh, above, vix, v3, r2, tb, hot, th, ief = raw(m)
        yr, mo = cal.year.values, cal.month.values
        u = k == "US"
        use = dict(a=bool(o["us200" if u else "ks200"]), b=bool(o["usvix" if u else "ksvix"]), c=(not u) and bool(o["ks2nd"]), d=False, e=u and bool(o["thrust"]), f=bool(o["us2" if u else "ks2x"]))
        w, L = F.engine(above, vix.values, v3.values, th, yr, mo, use)
        if not u and o["kshalf"]:
            w = np.where((yr % 2 == 0) & (mo <= 9), w * .5, w)
        off = {"now": sh, "bill": tb, "ief": ief}[o["shelter"]]
        h = hot & bool(o["hot"])
        S[k] = pd.DataFrame({"w": np.where(h, 0., w), "L": np.where(h, 1., L), "i": risk, "i2": r2, "off": np.where(h, tb, off)}, index=cal)
    cal = K.cal
    yr = cal.year.values
    w = np.ones(len(cal))
    if o["season"]:
        w = w * K.season
    if o["kqeven"]:
        w = w * ~K.even_bad
    if o["kq200"]:
        w = w * K.above
    U = raw("KR")
    tb, ief = (pd.Series(np.asarray(x), U[0]).reindex(cal).fillna(0).values for x in (U[7], U[10]))
    off = {"now": np.asarray(K.shelter), "bill": tb, "ief": ief}[o["shelter"]]
    if o["hotkq"]:
        h = pd.Series(U[8], U[0]).reindex(cal).ffill().fillna(False).values.astype(bool)
        w, off = np.where(h, 0., w), np.where(h, tb, off)
    S["KQ"] = pd.DataFrame({"w": w.astype(float), "L": np.where((w > 0) & (yr % 2 == 1) & bool(o["kq2"]), 2., 1.), "i": np.asarray(K.ir), "i2": np.asarray(K.lev2), "off": off}, index=cal).loc["2005-06-01":]
    for s in S.values():
        s["fx"] = 0.0
    return S


_t = {}


def trades(k, g):
    """신호 표. g: g3 위험 1~3, g2 1~2, all 등급 제외 없음"""
    if (k, g) in _t:
        return _t[(k, g)]
    m = "US" if k == "US" else "KR"
    if m not in _t:
        _t[m] = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
        _t["px" + m] = B3.us_full() if m == "US" else B3.kr_full()
    t = _t[m]
    t = t[t["kind"].isin(["P", "B"])]
    for f in (["등급C제외", "손익비3+", "cz1.77+", "지수200일선위"] if m == "US" else ["등급C제외", "수축8이하"]):
        t = t[V.FILT[f](t)]
    if m == "KR":
        t = t[t["sym"].map(B3.kr_meta()["market"]).eq({"KS": "KOSPI", "KQ": "KOSDAQ"}[k])]
        if g != "all":
            P = pickle.load(open(bt3.OUT / "pre_leader_KR.pkl", "rb"))
            q = P["F"]["변동성"].where(P["U"]).rank(axis=1, pct=True)
            i, j = q.index.searchsorted(t["sig_date"], side="right") - 1, q.columns.get_indexer(t["sym"])
            z = np.where((i >= 0) & (j >= 0), q.values[np.maximum(i, 0), np.maximum(j, 0)], np.nan)
            t = t[z <= {"g3": .6, "g2": .4}[g]]
    t = V.seq(t, "E5")
    _t[(k, g)] = t.assign(exit_date=t["d_E5"], exit_px=t["x_E5"])
    return _t[(k, g)]


_r = {}


def run(**ch):
    o = {**BASE, **ch}
    key = tuple(sorted(o.items()))
    if key in _r:
        return _r[key]
    S = index_rules(o)
    R = {}
    for k in S:
        r = FR.sleeve(S, k)
        g = o[k.lower()]
        if g != "off":
            m = "US" if k == "US" else "KR"
            t = trades(k, g)
            w = S[k]["w"].reindex(t["entry_date"], method="ffill").fillna(0).values
            L = S[k]["L"].reindex(t["entry_date"], method="ffill").fillna(1).values
            if (k == "KS" and o["ksgate"]) or (k == "KQ" and o["kqgate"]):
                t = t[w > 0]
                L = L[w > 0]
            if o["keep2"]:
                t = t[L < 2]
            ic = bt3._index_close(m).dropna()
            if not o["half"]:
                ic = pd.Series(np.arange(1, len(ic) + 1, dtype=float), ic.index)      # 늘 200일선 위로 취급
            r = AV.sim(m, t, _t["px" + m], ic, (1 + r).cumprod(), True, o["risk"], o["cap"])[0].pct_change().reindex(r.index).fillna(0)
        R[k] = r
    if o["reb"] == "Y":
        a = FR.account(R)
    else:
        d = pd.DataFrame(R).loc["2005-06-01":].fillna(0)
        p = d.index.to_period({"Q": "Q", "M": "M", "N": "Y"}[o["reb"]])
        f = ~p.duplicated() & (o["reb"] != "N")
        v, out = np.full(3, 1 / 3), np.zeros(len(d))
        for t in range(len(d)):
            b = v.sum()
            v = v * (1 + d.values[t])
            if f[t] and t:
                s = v.sum()
                v = np.full(3, (s - np.abs(v - s / 3).sum() * .001) / 3)
            out[t] = v.sum() / b - 1
        a = pd.Series(out, d.index)
    _r[key] = a
    return a


V_ = [
    ("지수·미국", "200일선 대피 빼기", dict(us200=0)), ("지수·미국", "VIX 30 재매수(급반등 포함) 빼기", dict(usvix=0, thrust=0)), ("지수·미국", "시장 폭 급반등 빼기", dict(thrust=0)), ("지수·미국", "홀수해 2배 빼기", dict(us2=0)),
    ("지수·공통", "고물가 규칙 빼기", dict(hot=0)), ("지수·공통", "고물가 규칙을 코스닥에도", dict(hotkq=1)), ("지수·공통", "대피 자산을 단기국채로", dict(shelter="bill")), ("지수·공통", "대피 자산을 중기채만", dict(shelter="ief")),
    ("지수·공통", "재조정 안 함", dict(reb="N")), ("지수·공통", "재조정 분기마다", dict(reb="Q")), ("지수·공통", "재조정 매달", dict(reb="M")),
    ("지수·코스피", "200일선 대피 빼기", dict(ks200=0)), ("지수·코스피", "VIX 재매수 빼기", dict(ksvix=0, ks2nd=0)), ("지수·코스피", "VIX 2차(2/3) 빼기", dict(ks2nd=0)), ("지수·코스피", "짝수해 1~9월 절반 빼기", dict(kshalf=0)), ("지수·코스피", "홀수해 2배 넣기", dict(ks2x=1)),
    ("지수·코스닥", "11~4월 계절 빼기", dict(season=0)), ("지수·코스닥", "짝수해 1~9월 대피 빼기", dict(kqeven=0)), ("지수·코스닥", "홀수해 2배 빼기", dict(kq2=0)), ("지수·코스닥", "200일선 조건 넣기", dict(kq200=1)),
    ("개별주·미국", "v6.1 규칙으로 매수", dict(us="on")), ("개별주·코스피", "안 함", dict(ks="off")), ("개별주·코스피", "위험 등급 제외 없앰", dict(ks="all")), ("개별주·코스피", "위험 1~2등급만", dict(ks="g2")), ("개별주·코스피", "코스피 지수 보유 중일 때만 매수", dict(ksgate=1)),
    ("개별주·코스닥", "안 함", dict(kq="off")), ("개별주·코스닥", "위험 등급 제외 없앰", dict(kq="all")), ("개별주·코스닥", "위험 1~2등급만", dict(kq="g2")), ("개별주·코스닥", "코스닥 지수 보유 중일 때만 매수", dict(kqgate=1)),
    ("개별주·한국", "안 함 (지수만)", dict(ks="off", kq="off")), ("개별주·한국", "위험 등급 제외 없앰", dict(ks="all", kq="all")), ("개별주·한국", "지수 2배 기간엔 새로 안 삼", dict(keep2=1)), ("개별주·한국", "1회 위험 0.5%", dict(risk=.005)), ("개별주·한국", "1회 위험 1.5%", dict(risk=.015)),
    ("개별주·한국", "1회 위험 2%", dict(risk=.02)), ("개별주·한국", "최대 5종목", dict(cap=5)), ("개별주·한국", "최대 12종목", dict(cap=12)), ("개별주·한국", "코스피 200일선 아래 위험 절반 빼기", dict(half=0)),
]


def main():
    pd.set_option("display.width", 230)
    base = run()
    m3 = lambda r: [met(r.loc[a:b]) for _, a, b in P3]
    fx = lambda r: {**{n: "{:.1f}%({:.0f}) {:.2f}".format(x[0] * 100, x[1] * 100, x[2]) for (n, _, _), x in zip(P3, m3(r))}, "전체": "{:.1f}%({:.0f}) {:.2f}".format(*[u * v for u, v in zip(met(r), (100, 100, 1))])}
    mo = lambda r: (1 + r).resample("ME").prod() - 1
    b0 = m3(base)
    chk = FR.account({**{k: FR.sleeve(FR.rules(legacy=True), k) for k in ("US",)}, **{k: FR.live_trades(k, FR.rules(legacy=True), B3.kr_meta(), ver="v6.3")[0] for k in ("KS", "KQ")}})
    print("기준 계좌가 full_rules 와 같은가:", f"{abs(chk - base).max():.1e}")
    rows, ok = [{"구분": "기준", "바꾼 것": "지금 운영", **fx(base)}], []
    for g, n, ch in V_:
        r = run(**ch)
        c = m3(r)
        t = FR.tt(mo(r) - mo(base))
        up = all(x[0] > y[0] and x[2] > y[2] for x, y in zip(c, b0))
        dn = all(x[0] < y[0] and x[2] < y[2] for x, y in zip(c, b0))
        v = ("채택·확실" if t >= 2 else "채택·약함") if up else ("지금이 나음·확실" if t <= -2 else "지금이 나음") if dn else "유지"
        if up:
            ok.append((g, n, ch))
        rows.append({"구분": g, "바꾼 것": n, **fx(r), "t": round(t, 1), "판정": v})
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    print("채택 후보:", [(g, n) for g, n, _ in ok])
    both = {}
    for _, _, c in ok:
        both.update(c)
    r = run(**both)
    print("합친 버전", both, fx(r), "t", round(FR.tt(mo(r) - mo(base)), 1))
    y = pd.concat([base, r], axis=1)
    print("해마다 (지금/고친 버전 %):", {int(a): "/".join(f"{((1 + v.iloc[:, j]).prod() - 1) * 100:.0f}" for j in range(2)) for a, v in y.groupby(y.index.year)})


if __name__ == "__main__":
    main()
