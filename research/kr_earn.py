"""한국 실적 발표로 이길 수 있나 (2026-12-24). python research/kr_earn.py   자료: data/bt/dart2/dart-연도/{filings,accounts}_연도.csv.gz + data/bt/dart/accounts.csv.gz(2015·2016)
이 파일은 진단용(대피·3시장 규칙 없음). 판정은 kr_earn_full.py (전체 규칙 계좌)

===== 결과 전에 고정 =====
발표일: 잠정실적 공시(I002) 제출일. 그 분기에 없으면 정기보고서 제출일. 제출 시각을 모르므로 반응 = 제출 전날 종가 ~ 다음 날 종가 (전 종목 평균 대비).
매수 = 제출일 + 2거래일 종가, 63거래일 보유, 편도 0.25%, 살아 있는 이벤트 동일가중 (5개 미만인 날은 코스피). 모두 위험 등급 1~3 안에서.
이익: 분기 영업이익의 전년 같은 분기 대비 증가액 / 전년 같은 분기 매출. 숫자는 정기보고서 제출일에 알 수 있는 것으로 봄(보수적). 연결 우선.
등급은 직전 63거래일 이벤트들 중 백분위.
 R1 반응 상위 10%                R2 반응 상위 10% & 아직 주도주 아님 (RS 40~80, 최근 126일 주도주 아님)   R3 반응 상위 10% & 이미 주도주
 G1 이익 증가 상위 10%           G2 이익 증가 상위 10% & 아직 주도주 아님    G3 흑자 전환
 G4 이익 증가 상위 30% & 보고서 반응 상위 30% & 아직 주도주 아님            G5 (피하기) 이익 증가 하위 10%
기간: R 은 2011~17 / 2018~26, G 는 2016~20 / 2021~26 (자료가 2015년부터)
합격: 두 기간 모두 1) 위험 1~3 전체 평균보다 높고 월 t >= 2.9 (2~2.9 는 단서)  2) 코스피보다 연수익과 샤프 높음  3) 3일·8일 더 늦게 사도 두 기간 모두 코스피보다 높음  4) 기여 상위 5종목 빼도 높음
"""
import pickle

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3
import reval as V
from beat_index import met

PR = [("2011~17", "2011", "2017"), ("2018~26", "2018", "2026")]
PG = [("2016~20", "2016", "2020"), ("2021~26", "2021", "2026")]
tt = lambda d: d.mean() / (d.std() / np.sqrt(len(d)))


def load(kind):
    import csv
    import glob
    import gzip
    d = [pd.read_csv(f, dtype=str) for f in sorted(glob.glob(f"data/bt/dart2/*/{kind}_*.csv.gz"))]
    if kind == "accounts":                                   # 첫 실행이 시간 초과로 끊겨 파일 끝이 잘렸음 -> 온전히 받은 2015·2016 만
        rows = []
        try:
            with gzip.open("data/bt/dart/accounts.csv.gz", "rt", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r["year"] in ("2015", "2016"):
                        rows.append(r)
        except EOFError:
            pass
        d.insert(0, pd.DataFrame(rows))
    return pd.concat(d, ignore_index=True)


def quarters():
    a = load("accounts")
    a["stock_code"] = a["stock_code"].str.strip().str.zfill(6)
    num = lambda s: pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
    for c in ("q_amt", "cum_amt", "prev_q_amt", "prev_cum_amt"):
        a[c] = num(a[c])
    a["acc"] = np.where(a["account"].str.startswith("매출"), "rev", np.where(a["account"].str.startswith("영업"), "op", "ni"))
    a = a[a["acc"].isin(["rev", "op"])]
    a["pri"] = (a["fs"] != "CFS").astype(int)
    a = a.sort_values("pri").drop_duplicates(["stock_code", "year", "reprt", "acc"])
    x = a.pivot(index=["stock_code", "year"], columns=["reprt", "acc"], values=["q_amt", "cum_amt", "prev_q_amt", "prev_cum_amt"])
    fs = a.pivot(index=["stock_code", "year"], columns=["reprt", "acc"], values="fs")
    rc = a.drop_duplicates(["stock_code", "year", "reprt"]).pivot(index=["stock_code", "year"], columns="reprt", values="rcept_no")
    out = []
    g = lambda c, r, k: x[(c, r, k)] if (c, r, k) in x else pd.Series(np.nan, x.index)
    for r, q in (("11013", 1), ("11012", 2), ("11014", 3), ("11011", 4)):
        d = {}
        for k in ("rev", "op"):
            if q < 4:
                d[k], d["p" + k] = g("q_amt", r, k), g("prev_q_amt", r, k)
            else:                                            # 4분기 = 연간 - 3분기 누적 (연결/별도가 같을 때만)
                same = fs[("11011", k)] == fs[("11014", k)] if ("11014", k) in fs else False
                d[k] = (g("q_amt", r, k) - g("cum_amt", "11014", k)).where(same)
                d["p" + k] = (g("prev_q_amt", r, k) - g("prev_cum_amt", "11014", k)).where(same)
        z = pd.DataFrame(d)
        z["q"], z["rcept"] = q, rc[r] if r in rc else None
        out.append(z.reset_index())
    z = pd.concat(out).dropna(subset=["op", "pop", "prev", "rcept"])
    z = z[(z["prev"] > 0)]
    z["date"] = pd.to_datetime(z["rcept"].astype(str).str[:8], errors="coerce")
    z["g"] = ((z["op"] - z["pop"]) / z["prev"]).clip(-2, 2)
    z["turn"] = (z["pop"] < 0) & (z["op"] > 0)
    # 정정 보고서 번호면 제출일이 크게 늦을 수 있음 -> 분기 말 뒤 140일 이내만
    end = pd.to_datetime(z["year"].astype(str) + "-" + (z["q"] * 3).astype(str).str.zfill(2) + "-01") + pd.offsets.MonthEnd(0)
    lag = (z["date"] - end).dt.days
    print("분기 실적", len(z), "제출까지 일수 중앙", int(lag.median()), "140일 넘음", f"{(lag > 140).mean() * 100:.0f}%")
    return z[(lag > 0) & (lag <= 140)]


def main():
    pd.set_option("display.width", 230)
    D = pickle.load(open(bt3.OUT / "pre_leader_KR.pkl", "rb"))
    px = B3.kr_full()
    cols = D["U"].columns
    C = pd.DataFrame({s: px[s]["Close"] for s in cols}).astype("float32").loc["2009":]
    cal, Z = C.index, C.ffill()
    U = D["U"].reindex(cal, method="ffill").fillna(False)
    vol = D["F"]["변동성"].where(D["U"]).rank(axis=1, pct=True)
    um = (Z / Z.shift(1) - 1).clip(-.4, .5)
    allm = um.where(U.shift(1).fillna(False).astype(bool)).mean(axis=1).fillna(0)
    safe = ((vol <= .6) & D["U"]).reindex(cal, method="ffill").fillna(False)
    uni = um.where(safe.shift(1).fillna(False).astype(bool)).mean(axis=1).fillna(0)
    ix = V.index_tr("KR").reindex(cal).ffill().pct_change()
    zc, ci, me = Z.values, {s: i for i, s in enumerate(cols)}, D["me"]
    cu = allm.values

    def table(dates):
        ev = []
        for s, dts in dates.items():
            if s not in ci:
                continue
            j, last = ci[s], -99
            for d0, extra in dts:
                d = cal.searchsorted(d0)
                if d - last < 40 or d < 5 or d + 2 >= len(cal) or not U.iat[d - 1, j] or not zc[d - 1, j] > 0:
                    continue
                last = d
                m = me.searchsorted(cal[d - 1], side="right") - 1
                car = zc[d + 1, j] / zc[d - 1, j] - 1 - ((1 + cu[d]) * (1 + cu[d + 1]) - 1)
                ev.append((s, d, car, vol.iat[m, j], D["rs"].iat[m, j], bool(D["lead"].iat[m, j]), bool(D["was"].iat[m, j]), *extra))
        ev = pd.DataFrame(ev, columns=["s", "d", "car", "vol", "rs", "lead", "was", "g", "turn"]).sort_values(["d", "s"]).reset_index(drop=True)
        d = ev["d"].values
        lo, hi = np.searchsorted(d, d - 63), np.searchsorted(d, d)
        for c in ("car", "g"):
            v = ev[c].values.astype(float)
            ev["p_" + c] = [np.nanmean(v[a:b] < x) if b - a >= 60 and np.isfinite(x) else np.nan for a, b, x in zip(lo, hi, v)]
        return ev

    def port(ev, q, wait=2, hold=63, skip=()):
        s_, n_, con = np.zeros(len(cal)), np.zeros(len(cal)), {}
        for s, a in zip(ev["s"][q], ev["d"][q]):
            if s in skip or a + wait + 1 >= len(cal):
                continue
            b, e = a + wait, min(a + wait + hold, len(cal) - 1)
            p = zc[b:e + 1, ci[s]]
            r = np.clip(p[1:] / p[:-1] - 1, -.4, .5)
            r[0] -= .0025
            r[-1] -= .0025
            s_[b + 1:e + 1] += r
            n_[b + 1:e + 1] += 1
            con[s] = con.get(s, 0) + p[-1] / p[0] - 1
        r = pd.Series(np.where(n_ > 0, s_ / np.maximum(n_, 1), np.nan), cal)
        return r.where(pd.Series(n_, cal) >= 5, ix), con, np.median(n_[cal >= "2016"])

    def judge(nm, ev, q, PER):
        r, con, k = port(ev, q)
        top = sorted(con, key=con.get, reverse=True)[:5]
        g = lambda x: [met(x.loc[a:b].fillna(0)) for _, a, b in PER]
        c, i0, u0 = g(r), g(ix), g(uni)
        lo = PER[0][1]
        m = lambda x: (1 + x.loc[lo:].fillna(0)).resample("ME").prod() - 1
        t, ti = tt(m(r) - m(uni)), tt(m(r) - m(ix))
        al = [port(ev, q, w)[0] for w in (5, 10)]
        ok = lambda x: all(y[0] > z[0] for y, z in zip(g(x), i0))
        a = all(x[0] > y[0] for x, y in zip(c, u0))
        o = {"방법": nm, **{pn: f"{x[0] * 100:.1f}%({x[1] * 100:.0f}) {x[2]:.2f}" for (pn, _, _), x in zip(PER, c)}, "평균 대비 t": round(t, 1), "코스피 대비 t": round(ti, 1),
             "늦게 사면(연%)": "/".join(f"{met(x.loc[lo:].fillna(0))[0] * 100:.0f}" for x in al), "보유": int(k), "이벤트": int(q.sum())}
        o["1평균 2지수 3늦춤 4상위뺌"] = ("O" if a and t >= 2.9 else "△" if a and t >= 2 else "X") + ("O" if all(x[0] > y[0] and x[2] > y[2] for x, y in zip(c, i0)) else "X") + ("O" if all(map(ok, al)) else "X") + ("O" if ok(port(ev, q, skip=top)[0]) else "X")
        return o

    def after(ev, col, PER, nm):
        q = np.ceil(ev[col] * 5).clip(1, 5)
        lu = np.log1p(allm).cumsum().values
        f = pd.Series([zc[a + 65, ci[s]] / zc[a + 2, ci[s]] - np.exp(lu[a + 65] - lu[a + 2]) if a + 65 < len(cal) else np.nan for s, a in zip(ev["s"], ev["d"])]).clip(-1, 4)
        y = cal[ev["d"]].year
        print(f"{nm} 5등분 뒤 63일 (전 종목 평균 대비 %):", {pn: {int(k): round(v * 100, 1) for k, v in f[(y >= int(a)) & (y <= int(b))].groupby(q).mean().items()} for pn, a, b in PER})
        return f

    F = load("filings")
    F["stock_code"] = F["stock_code"].fillna("")
    F = F[F["stock_code"].str.len() == 6]
    pre = F[(F["kind"] == "I002") & F["report_nm"].str.contains("잠정") & ~F["report_nm"].str.contains("자회사|정정|첨부|월")]
    rep = F[F["kind"].str.startswith("A") & ~F["report_nm"].str.contains("정정|첨부")]
    print("잠정실적", len(pre), "정기보고서", len(rep), "|", pre["report_nm"].value_counts().head(4).to_dict())
    pre, rep = pre.assign(t=pd.to_datetime(pre["date"])), rep.assign(t=pd.to_datetime(rep["date"]))
    dates = {}
    rg = {s: np.sort(x.values) for s, x in rep.groupby("stock_code")["t"]}
    pg = {s: np.sort(x.values) for s, x in pre.groupby("stock_code")["t"]}
    n1 = n2 = 0
    for s in set(rg) | set(pg):
        a, b = pg.get(s, np.array([], "M8[ns]")), rg.get(s, np.array([], "M8[ns]"))
        keep = [x for x in b if not len(a) or not ((a <= x) & (a >= x - np.timedelta64(60, "D"))).any()]
        n1, n2 = n1 + len(a), n2 + len(keep)
        dates[s] = [(pd.Timestamp(x), (np.nan, False)) for x in np.sort(np.concatenate([a, np.array(keep, "M8[ns]")]))]
    R = table(dates)
    print("발표일 출처: 잠정", n1, "보고서", n2, "| 시험 이벤트", len(R), R.groupby(cal[R["d"]].year).size().to_dict())
    q = quarters().sort_values("date")
    Gd = {s: [(r.date, (r.g, bool(r.turn))) for r in x.itertuples()] for s, x in q.groupby("stock_code")}
    G = table(Gd)
    print("이익 이벤트", len(G), G.groupby(cal[G["d"]].year).size().to_dict())
    after(R, "p_car", PR, "발표 반응")
    after(G, "p_g", PG, "이익 증가")
    low = lambda e: e["vol"] <= .6
    np_ = lambda e: ~e["lead"] & ~e["was"] & e["rs"].between(40, 80)
    f = lambda x, PER: {pn: "{:.1f}%({:.0f}) {:.2f}".format(*[u * v for u, v in zip(met(x.loc[a:b].fillna(0)), (100, 100, 1))]) for pn, a, b in PER}
    for ev, PER, M in ((R, PR, {"R1 반응 상위 10%": low(R) & (R["p_car"] >= .9), "R2 〃 · 되기 전": low(R) & (R["p_car"] >= .9) & np_(R), "R3 〃 · 이미 주도주": low(R) & (R["p_car"] >= .9) & R["lead"]}),
                       (G, PG, {"G1 이익 증가 상위 10%": low(G) & (G["p_g"] >= .9), "G2 〃 · 되기 전": low(G) & (G["p_g"] >= .9) & np_(G), "G3 흑자 전환": low(G) & G["turn"],
                                "G4 이익·반응 상위 30% · 되기 전": low(G) & (G["p_g"] >= .7) & (G["p_car"] >= .7) & np_(G), "G5 (피하기) 이익 하위 10%": low(G) & (G["p_g"] < .1)})):
        rows = [{"방법": "코스피", **f(ix, PER)}, {"방법": "위험 1~3 전체", **f(uni, PER)}] + [judge(n, ev, m, PER) for n, m in M.items()]
        print()
        print(pd.DataFrame(rows).fillna("").to_string(index=False))
    w = D["will"]
    x = R[np_(R) & low(R)]
    z = pd.DataFrame([(p, bool(w.iat[me.searchsorted(cal[d]), ci[s]])) for p, s, d in zip(x["p_car"], x["s"], x["d"]) if np.isfinite(p) and cal[d] <= me[-7]], columns=["p", "w"])
    print("\n되기 전 종목이 발표 뒤 6개월 안에 주도주가 된 비율:", {n: f"{z[m].w.mean() * 100:.0f}%" for n, m in (("반응 상위10%", z.p >= .9), ("중간", z.p.between(.3, .7)), ("하위10%", z.p < .1))})
    pickle.dump({"R": R, "G": G}, open(bt3.OUT / "kr_earn_events.pkl", "wb"))


if __name__ == "__main__":
    main()
