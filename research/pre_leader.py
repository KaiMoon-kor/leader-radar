"""주도주가 되기 전에 사는 모델 연구 (2026-12-24 사용자 요청). python research/pre_leader.py feats | test

===== 결과를 보기 전에 고정 =====
자료: 매월 말, 거래대금 하한 통과 종목 (한국 상폐 포함, 미국 현재 상장 -> 반드시 '같은 종목들의 평균' 과도 비교)
예측 대상: 다음 63거래일 수익의 그달 순위. 매년 1월, 그 전 해 9월까지의 표본으로만 다시 학습 (결과를 모르는 최근 3개월 제외)
모델: 특징을 그달 순위(-0.5~0.5)로 바꾼 릿지 회귀. 규제 강도는 하나(표본당 0.01)로 고정, 특징은 아래 전부 사용 (고르지 않음)
  + 비선형을 위해 각 특징의 제곱(가운데가 좋은지)도 포함
묶음
  전체 / 전단계: RS 80 미만이고 최근 126일 동안 주도주(추세+RS80)였던 적 없음 / 주도주: 추세+RS80
포트폴리오: 묶음 안 점수 상위 20종목, 매월 1/3씩 3개월 보유(겹치는 3묶음), 동일가중, 편도 비용 미국 0.1% 한국 0.25%, 전날 종가로 판단해 다음 날 종가 매매
기간: 검증 2010~17, 시험 2018~26 (그 전 2000~09 도 보여 줌)
합격 (모두): 1) 검증·시험 모두 같은 종목들 평균보다 높고 합친 월 t >= 2  2) 검증·시험 모두 지수보다 연수익과 샤프가 높음 (200일선 아래면 현금으로 두는 형태도 허용)
 3) 상위 20 대신 10·40 이어도, 3개월 대신 1·6개월 보유여도 방향이 같음  4) 가장 크게 기여한 5종목을 빼도 지수보다 높음
추가로 답할 것: 앞으로 6개월 안에 주도주가 될 종목을 맞힐 수 있는가, 맞히면 돈이 되는가(미리 알았다면 / 모델로는)
"""
import pickle
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import priority as PR
import reval as V
from beat_index import met
from bt2 import MIN_VAL

H = 63
LEAK = {"주가수준", "크기"}   # 크기(가격×거래량): 한국은 가격만 분할 반영되고 거래량은 아닐 수 있어 같은 문제가 생길 수 있음
P = [("2000~09", "2000", "2009"), ("검증10~17", "2010", "2017"), ("시험18~26", "2018", "2026")]


def earn_feats(me, cols):
    """미국 실적 (공시일 기준): 매출 yoy, 그 가속, 영업이익 개선/매출. 799종목만, 나머지 NaN"""
    fin = pickle.load(open("data/bt/sec_fin.pkl", "rb"))
    out = {k: pd.DataFrame(np.nan, index=me, columns=cols, dtype="float32") for k in ("rev_yoy", "rev_acc", "op_chg", "since")}
    for s in cols:
        f = fin.get(s)
        if not isinstance(f, dict) or "rev" not in f or len(f["rev"]) < 6:
            continue
        r = f["rev"].drop_duplicates("end").set_index("end").sort_index()
        prev = r["val"].reindex(r.index - pd.Timedelta(days=364), method="nearest", tolerance=pd.Timedelta(days=20)).values
        y = pd.Series(r["val"].values / np.where(prev > 0, prev, np.nan) - 1, r.index).clip(-1, 5)
        d = pd.DataFrame({"filed": r["filed"].values, "y": y.values, "acc": y.diff().values})
        if "op" in f and len(f["op"]) >= 6:
            o = f["op"].drop_duplicates("end").set_index("end").sort_index()["val"]
            po = o.reindex(o.index - pd.Timedelta(days=364), method="nearest", tolerance=pd.Timedelta(days=20)).values
            d["op"] = ((o - po) / r["val"].reindex(o.index).abs()).reindex(r.index).clip(-1, 1).values
        else:
            d["op"] = np.nan
        d = d.sort_values("filed").drop_duplicates("filed", keep="last")
        i = d["filed"].searchsorted(me, side="right") - 1           # 공시일 이후 다음 날부터 알 수 있음 (월말 매매는 다음 날)
        ok = (i >= 0)
        age = np.where(ok, (me - pd.DatetimeIndex(d["filed"].values[np.clip(i, 0, None)])).days, 999)
        ok &= age < 140
        for k, c in (("rev_yoy", "y"), ("rev_acc", "acc"), ("op_chg", "op")):
            out[k][s] = np.where(ok, d[c].values[np.clip(i, 0, None)], np.nan)
        out["since"][s] = np.where(ok, -age, np.nan)
    return out


def feats(markets=("US", "KR"), off=0):
    """off: 월말에서 며칠(거래일) 뒤를 판단일로 쓸지 (매매 날짜 운 시험용)"""
    for m in markets:
        px = B3.us_full() if m == "US" else B3.kr_full()
        fr = lambda c, t="float32": pd.DataFrame({s: d[c] for s, d in px.items()}).astype(t).loc["1992":]
        C, V_, Hi, Lo = fr("Close"), fr("Volume"), fr("High"), fr("Low")
        dv = C * V_
        d20 = dv.rolling(20, min_periods=15).mean()
        med = d20.median(axis=1).rolling(250, min_periods=20).mean()
        ok = d20.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
        s50, s150, s200 = (C.rolling(n).mean() for n in (50, 150, 200))
        hi, lo = C.rolling(252).max(), C.rolling(252).min()
        tt = (C > s50) & (s50 > s150) & (s150 > s200) & (s200 > s200.shift(22)) & (C >= lo * 1.3) & (C >= hi * 0.75)
        rs = (0.4 * (C / C.shift(63) - 1) + 0.2 * (C / C.shift(126) - 1) + 0.2 * (C / C.shift(189) - 1) + 0.2 * (C / C.shift(252) - 1)).where(ok).rank(axis=1, pct=True) * 100
        lead = (tt & (rs >= 80)).fillna(False)
        was = lead.rolling(126, min_periods=1).max() > 0
        will = lead[::-1].rolling(126, min_periods=1).max()[::-1].shift(-1) > 0
        lr = np.log(C / C.shift(1)).clip(-.4, .4)
        me = pd.DatetimeIndex(C.index.to_series().groupby(C.index.to_period("M")).max().values)
        if off:
            k = C.index.get_indexer(me) + off
            me = C.index[k[k < len(C)]]
        me = me[me >= "1994-01-01"]
        a = lambda x: x.reindex(me).astype("float32")
        r = lambda n, k=0: C.shift(k) / C.shift(n) - 1
        F = {"r21": a(r(21)), "r63": a(r(63)), "r126": a(r(126)), "r252_21": a(r(252, 21)), "가속": a(r(63) - r(126, 63)), "고가근접": a(C / hi), "저가대비": a(C / lo - 1),
             "200일선거리": a(C / s200 - 1), "200일선기울기": a(s200 / s200.shift(42) - 1), "50일선거리": a(C / s50 - 1), "변동성": a(lr.rolling(120, min_periods=80).std()),
             "변동성수축": a(lr.rolling(20).std() / lr.rolling(120, min_periods=80).std()), "거래증가20": a(d20 / dv.rolling(120, min_periods=80).mean()),
             "거래증가60": a(dv.rolling(60, min_periods=40).mean() / dv.rolling(252, min_periods=180).mean()), "크기": a(d20), "최대상승": a(lr.rolling(21).max()),
             "상승일거래": a(dv.where(lr > 0).rolling(50, min_periods=10).sum() / dv.rolling(50, min_periods=30).sum()), "종가위치": a(((C - Lo) / (Hi - Lo).replace(0, np.nan)).rolling(20, min_periods=10).mean()),
             "주가수준": a(C), "고점후기간": a((C >= hi * 0.999).astype("float32").rolling(252, min_periods=200).apply(lambda x: len(x) - np.max(np.flatnonzero(x), initial=0), raw=True)) if False else a(C.rolling(63).max() / hi)}
        sec = pd.Series(PR.sectors(m))
        cols = [c for c in C.columns if c in sec.index]
        ga = sec[cols]
        up200 = (C > s200).astype("float32").where(ok & s200.notna())
        def ind(x, tr=None):
            z = a(x.where(ok))[cols].T
            g = z.groupby(ga).transform("mean").where(z.groupby(ga).transform("count") >= 4)
            return g.T.reindex(columns=C.columns).astype("float32")
        i63, i126, br = ind(r(63).clip(upper=4)), ind(r(126).clip(upper=4)), ind(up200)
        F.update({"업종63": i63, "업종126": i126, "업종폭": br, "업종폭변화": br - ind(up200.shift(63)), "업종대비63": F["r63"] - i63})
        if m == "KR":
            fo = pickle.load(open("data/bt/kr_foreign.pkl", "rb"))
            fo = pd.DataFrame({s: v for s, v in fo.items() if s in C.columns}).reindex(C.index).ffill(limit=10).reindex(columns=C.columns)
            F.update({"외국인비중": a(fo), "외국인변화63": a(fo - fo.shift(63)), "외국인변화21": a(fo - fo.shift(21))})
        else:
            F.update({f"실적_{k}": v for k, v in earn_feats(me, C.columns).items()})
        Z = C.ffill()
        pos = C.index.get_indexer(me)
        fut = lambda h: pd.DataFrame([(Z.iloc[min(i + 1 + h, len(Z) - 1)].values / Z.iloc[i + 1].values - 1) if i + 1 + h < len(Z) else np.full(Z.shape[1], np.nan) for i in pos], index=me, columns=C.columns, dtype="float32")
        U = (a(ok.astype("float32")) > 0) & a(rs).notna()
        pickle.dump({"F": F, "U": U, "rs": a(rs), "lead": a(lead.astype("float32")) > 0, "was": a(was.astype("float32")) > 0, "will": a(will.astype("float32")) > 0,
                     "y": fut(H).clip(upper=4), "y126": fut(126).clip(upper=4), "close": Z.astype("float32"), "me": me, "sec": sec}, open(bt3.OUT / (f"pre_leader_{m}.pkl" if not off else f"pre_leader_{m}_{off}.pkl"), "wb"))
        print(m, "특징", len(F), "월", len(me), "월평균 종목", int(U.sum(axis=1).mean()), "전단계", int((U & ~(a(was.astype('float32')) > 0) & (a(rs) < 80)).sum(axis=1).mean()), flush=True)


def model(D):
    """연 1회 재학습 릿지. 반환 점수(월×종목), 연도별 계수"""
    F, U, y, me = D["F"], D["U"].values, D["y"], D["me"]
    # 주가수준은 분할·배당 반영 가격이라 미래 정보가 섞임 (나중에 오른 종목일수록 과거 가격이 낮게 기록) -> 제외 (2026-12-24 발견)
    names = [n for n in F if n not in LEAK]
    X = []
    for n in names:
        z = F[n].where(D["U"]).rank(axis=1, pct=True).values - 0.5
        X.append(np.nan_to_num(z, nan=0.0).astype("float32"))
    X = np.stack(X + [x ** 2 - 1 / 12 * (np.abs(x) > 0) for x in X], axis=-1)
    Y = (y.where(D["U"]).rank(axis=1, pct=True) - 0.5).values
    S, B = np.full(Y.shape, np.nan, "float32"), {}
    for yr in range(2000, 2027):
        tr = np.asarray(me < pd.Timestamp(f"{yr - 1}-10-01"))
        te = np.asarray(me.year == yr) | ((yr == 2000) & False)
        q = U & np.isfinite(Y) & tr[:, None]
        x, t = X[q], Y[q]
        w = np.linalg.solve(x.T @ x + 0.01 * len(x) * np.eye(x.shape[1]) * x.var(), x.T @ t)
        S[te] = np.where(U[te], X[te] @ w, np.nan)
        B[yr] = pd.Series(w, names + [f"{n}²" for n in names])
    return pd.DataFrame(S, me, y.columns), pd.DataFrame(B)


def port(D, score, mask, n, hold, cost, drop=()):
    """매월 1/hold 씩 교체하는 hold 개 묶음의 평균. 일별 수익"""
    C, me = D["close"], D["me"]
    pos = C.index.get_indexer(me) + 1
    s = score.where(mask)
    if drop:
        s = s.drop(columns=[c for c in drop if c in s.columns])
    R = pd.DataFrame(0.0, index=C.index, columns=range(hold))
    act = pd.DataFrame(False, index=C.index, columns=range(hold))
    contrib, old = {}, {}
    for k in range(len(me)):
        r = s.iloc[k].dropna()
        if len(r) < 5 or pos[k] >= len(C) - 1:
            continue
        pick = r.nlargest(n).index
        a, b = pos[k], pos[min(k + hold, len(me) - 1)] if k + hold < len(me) else len(C) - 1
        w = C[pick].iloc[a:b + 1]
        w = (w / w.iloc[0]).fillna(1.0).clip(upper=6)
        e = w.mean(axis=1)
        j = k % hold
        R.iloc[a + 1:b + 1, j] = (e / e.shift(1) - 1).values[1:]
        act.iloc[a + 1:b + 1, j] = True
        ov = len(set(pick) & set(old.get(j, []))) / max(len(pick), 1)
        if b > a:
            R.iloc[a + 1, j] -= 2 * (1 - ov) * cost
        old[j] = list(pick)
        if me[k] >= pd.Timestamp("2010-01-01"):
            for c, v in (w.iloc[-1] - 1).items():
                contrib[c] = contrib.get(c, 0) + v
    return R.where(act).mean(axis=1), contrib


def line(nm, r, ew, ix, gate=None):
    o = {"방법": nm}
    ok1, ok2 = [], []
    for pn, lo, hi in P:
        x = pd.concat([r, ew, ix], axis=1).loc[lo:hi].dropna()
        A = [met(x.iloc[:, k]) for k in range(3)]
        o[pn] = f"{A[0][0] * 100:.1f}%({A[0][1] * 100:.0f}) {A[0][2]:.2f}"
        if pn != "2000~09":
            ok1.append(A[0][0] > A[1][0])
            ok2.append(A[0][0] > A[2][0] and A[0][2] > A[2][2])
    x = pd.concat([r, ew, ix], axis=1).loc["2010":].dropna()
    m = (1 + x).resample("ME").prod() - 1
    t = lambda d: d.mean() / (d.std() / np.sqrt(len(d)))
    o["평균대비 월t"], o["지수대비 월t"] = round(t(m.iloc[:, 0] - m.iloc[:, 1]), 1), round(t(m.iloc[:, 0] - m.iloc[:, 2]), 1)
    o["기준1 평균"], o["기준2 지수"] = "O" if all(ok1) and o["평균대비 월t"] >= 2 else "X", "O" if all(ok2) else "X"
    return o


def test():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    for m in ("US", "KR"):
        D = pickle.load(open(bt3.OUT / f"pre_leader_{m}.pkl", "rb"))
        S, B = model(D)
        U, rs = D["U"], D["rs"]
        pre = U & (rs < 80) & ~D["was"]
        G = {"전체": U, "전단계(되기 전)": pre, "주도주(이미)": U & D["lead"]}
        cost = 0.001 if m == "US" else 0.0025
        ix = V.index_tr(m).reindex(D["close"].index).ffill().pct_change()
        ic = bt3._index_close(m).reindex(D["close"].index).ffill()
        up = (ic > ic.rolling(200).mean()).shift(1).fillna(False).astype(bool)
        ew, _ = port(D, U.astype(float).where(U), U, 100000, 1, cost)
        print(f"\n{'=' * 22} {m}")
        y = D["y"]
        rows = []
        for g, q in G.items():
            o = {"묶음": g}
            for pn, lo, hi in P:
                c, top = [], []
                for t in S.loc[lo:hi].index:
                    z = pd.concat([S.loc[t], y.loc[t]], axis=1)[q.loc[t]].dropna()
                    if len(z) >= 30:
                        c.append(z.rank().corr().iloc[0, 1])
                        k = z.iloc[:, 0].rank(pct=True)
                        top.append(z.iloc[:, 1][k > .9].mean() - z.iloc[:, 1].mean())
                c, top = np.array(c), np.array(top)
                o[pn] = f"순위상관 {c.mean():+.3f} (t {c.mean() / (c.std() / np.sqrt(len(c) / 3)):+.1f}), 상위10% {top.mean() * 100:+.1f}%p/3개월" if len(c) else "-"
            rows.append(o)
        print("예측력 (다음 3개월)")
        print(pd.DataFrame(rows).to_string(index=False))
        rows = [line("지수", ix, ew, ix), line("같은 종목 전체 평균", ew, ew, ix)]
        keep = {}
        for g, q in G.items():
            r, con = port(D, S, q, 20, 3, cost)
            keep[g] = (r, con)
            rows.append(line(f"{g} 상위 20", r, ew, ix))
            rows.append(line("  + 지수 200일선 아래면 현금", r.where(up, 0.0), ew, ix))
            top5 = sorted(con, key=con.get, reverse=True)[:5]
            rows.append(line("  기여 상위 5 뺌", port(D, S, q, 20, 3, cost, top5)[0], ew, ix))
            for n, h in ((10, 3), (40, 3), (20, 1), (20, 6)):
                rows.append(line(f"  {n}종목 {h}개월", port(D, S, q, n, h, cost)[0], ew, ix))
        print("\n포트폴리오 연수익(최대낙폭) 샤프, 비용 포함 세금 전")
        print(pd.DataFrame(rows).to_string(index=False))
        # 주도주가 될 종목 맞히기
        w, y6 = D["will"], D["y126"]
        rows = []
        for pn, lo, hi in P:
            q = pre.loc[lo:hi]
            q = q[q.index < "2026-06-01"]
            W, Y = w.reindex(q.index).where(q), y6.reindex(q.index).where(q)
            top = S.reindex(q.index).where(q).rank(axis=1, ascending=False) <= 20
            f = lambda k: float(np.nanmean(k.values.astype(float)))
            rows.append({"기간": pn, "되기 전 종목 중 6개월 안 주도주 된 비율": f"{f(W) * 100:.0f}%", "모델 상위20 적중": f"{f(W.where(top)) * 100:.0f}%", "된 종목 6개월 수익(미리 알았다면)": f"{f(Y.where(W == 1)) * 100:+.0f}%",
                         "안 된 종목": f"{f(Y.where(W == 0)) * 100:+.0f}%", "모델 상위20": f"{f(Y.where(top)) * 100:+.1f}%", "되기 전 평균": f"{f(Y) * 100:+.1f}%"})
        print("\n주도주가 될 종목을 미리 맞힐 수 있나")
        print(pd.DataFrame(rows).to_string(index=False))
        b = B[[c for c in B if c >= 2010]]
        z = (b.mean(axis=1) / b.std(axis=1)).where(lambda s: s.abs() > 2).dropna()
        print("\n매년 부호가 안정된 특징 (평균 계수×1000):", (b.mean(axis=1)[z.index] * 1000).sort_values().round(0).astype(int).to_dict())
        pickle.dump({"S": S, "keep": keep, "ew": ew, "ix": ix, "B": B}, open(bt3.OUT / f"pre_leader_res_{m}.pkl", "wb"))


if __name__ == "__main__":
    feats() if sys.argv[1:] == ["feats"] else test()
