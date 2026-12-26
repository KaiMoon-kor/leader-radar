"""실제 규칙 전부를 그대로 돌리는 공용 계좌 백테스트 (2026-12-24 사용자 지시: 앞으로 모든 시험의 판정은 여기서). python research/full_rules.py

계좌 (원화, 2005-06~): 미국·코스피·코스닥 세 칸 1/3씩, 매년 1월 첫 거래일에만 다시 맞춤. 칸마다 playbook.py 규칙
 미국   : S&P500 200일선 위 지수(홀수해 2배는 playbook.US_ODD_2X 를 따름) / 아래 대피(IEF 50 + XLP·XLU·XLV 50) -> VIX 30 이상 1/3 -> 시장 폭 급반등이면 전부. 고물가 상승이면 전부 단기국채
 코스피 : 200일선 위 지수 1배 / 아래 대피 -> VIX 30 이상 1/3 -> VIX < 0.95 VIX3M 이면 2/3. 짝수해 1~9월 절반. 고물가 상승이면 전부 단기국채
 코스닥 : 11~4월 보유, 5~10월 대피, 짝수해 1~9월 대피, 홀수해 2배. 200일선·고물가 규칙 없음
 개별주 : v6.4 - 미국 매수 없음(참고용). 한국은 등급 C 제외, 마지막 수축 8% 이하, 코스피는 위험 등급 1~3, 코스닥은 지수 보유 기간에만(등급 무관), 1회 1%(코스피 200일선 아래 0.5%), 종목당 25%, 칸당 최대 8종목,
          거래량 실린 50일선 이탈·손절가에서 매도. 살 돈은 그 칸에서 빼고 팔면 그 칸으로.
2026-12-26 부터 계산은 live_engine.py (실제 report.action 을 부름). 이전 계산은 legacy=True 로만 재현. 무엇을 고쳤는지는 live_engine.py 설명 참고.
다르거나 단순화한 점: 코스피·코스닥 지수와 개별주 모두 배당 제외, 한국 계좌를 칸별로 따로 1% 적용, 세금 전.

===== 결과 전에 고정 =====
시험: 각 방법을 '그 칸의 지수 자리' 에 넣는다 (대피·비중·달력 규칙은 그대로, 개별주는 2배 없음). 칸은 하나씩, 그리고 주도주 추세추종 T1~T5 는 세 칸 모두.
비교 = 지수로 채운 같은 전체 계좌. 합격 = 2010~17, 2018~26 모두 계좌 연수익·샤프 높음 + 합친 월 t >= 2.9 (2~2.9 단서).
한국 방법은 코스피 종목과 코스닥 종목을 나눠 각자 자기 칸에 넣는다.

python research/full_rules.py v6 : 2026-12-24 변경 전 규칙(v6)으로 (사용자 지시, 결과 전에 고정)
 미국 칸 홀수해 200일선 위 2배 / 미국 개별주 실제 매수(등급 C 제외, 손익비 3, cz 1.77, SPY 200일선 위) / 한국 위험 등급 제외 없음. 나머지는 같음.
 판정 기준과 방법 목록은 위와 같음. 개별주는 2배가 없어 홀수해에 불리하므로, 추세추종은 '홀수해 2배인 날은 지수를 그대로 두고 1배인 날만 주도주' 도 같이 봄.
"""
import contextlib
import io
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import playbook as PB
from beat_index import met

with contextlib.redirect_stdout(io.StringIO()):
    import macro_index as MX
K, D = MX.F.K, MX.D
PER = [("2010~17", "2010", "2017"), ("2018~26", "2018", "2026")]
ALL = PER + [("2005~26", "2005", "2026")]
NAME = {"US": "미국", "KS": "코스피", "KQ": "코스닥"}
f3 = lambda r, P=ALL: {p: "{:.1f}%({:.0f}) {:.2f}".format(*[u * v for u, v in zip(met(r.loc[a:b]), (100, 100, 1))]) for p, a, b in P}
mo = lambda r: (1 + r.loc["2010":]).resample("ME").prod() - 1
tt = lambda d: d.mean() / (d.std() / np.sqrt(len(d)))


def rules(old=False, legacy=False):
    """칸별 {w 지수 비중, L 배수, i 지수 1배 수익, i2 2배 수익, off 나머지 자산 수익, fx}. old: v6, legacy: 2026-12-26 이전 계산(첫 150일 대피) 재현용"""
    if not old and not legacy:
        import live_engine as LE
        return LE.index_rules()
    out = {}
    for k, m in (("US", "US"), ("KS", "KR")):
        cal, risk, r2, sh, tb, w, L, hot = MX.build(m)
        w = np.where(hot, 0.0, w)
        off = pd.Series(np.where(hot, tb, sh), cal)
        fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0) if k == "US" else pd.Series(0.0, cal)
        out[k] = pd.DataFrame({"w": w, "L": np.where(hot, 1.0, L) if (old or PB.US_ODD_2X) and k == "US" else 1.0, "i": risk, "i2": r2, "off": off, "fx": fr, "hot": hot}, index=cal)
    cal = K.cal
    w = (K.season & ~K.even_bad).astype(float)
    out["KQ"] = pd.DataFrame({"w": w, "L": np.where((w > 0) & (cal.year.values % 2 == 1), 2.0, 1.0), "i": K.ir, "i2": K.lev2, "off": K.shelter, "fx": 0.0, "hot": False}, index=cal).loc["2005-06-01":]
    return out


def sleeve(S, k, strat=None, keep2=False):
    """strat: 그 칸 지수 자리에 넣을 방법의 현지 통화 일별 수익 (없는 날은 지수). 2배는 지수에만."""
    s = S[k]
    if strat is None:
        on, L, c = np.where(s["L"] >= 2, s["i2"], s["i"]), s["L"], 0.001
    else:
        x = strat.reindex(s.index)
        on, L, c = ((1 + x) * (1 + s["fx"]) - 1).where(x.notna(), s["i"]).values, 1.0, 0.0015 if k == "US" else 0.003
        if keep2:                                            # 2배인 날은 지수 2배를 그대로
            two = (s["L"] >= 2).values
            on, L = np.where(two, s["i2"], on), np.where(two, 2.0, 1.0)
            sw = pd.Series(two & (s["w"] > 0).values, s.index).astype(int).diff().abs().fillna(0)
            return s["w"] * on + (1 - s["w"]) * s["off"] - (s["w"] * L).diff().abs().fillna(0).clip(upper=1) * c - sw * 0.001
    return s["w"] * on + (1 - s["w"]) * s["off"] - (s["w"] * L).diff().abs().fillna(0) * c


def account(R):
    """R: {칸: 일별 수익}. 1/3 씩, 1월 첫 거래일에만 재조정 (옮긴 금액의 0.1%)."""
    d = pd.DataFrame(R).loc["2005-06-01":].fillna(0)
    first = ~d.index.to_period("Y").duplicated()
    v, out = np.full(3, 1 / 3), np.zeros(len(d))
    a = d.values
    for t in range(len(d)):
        b = v.sum()
        v = v * (1 + a[t])
        if first[t] and t:
            s = v.sum()
            v = np.full(3, (s - np.abs(v - s / 3).sum() * 0.001) / 3)
        out[t] = v.sum() / b - 1
    return pd.Series(out, d.index)


def verdict(r, base):
    a, b = ([met(x.loc[lo:hi]) for _, lo, hi in PER] for x in (r, base))
    w = all(x[0] > y[0] and x[2] > y[2] for x, y in zip(a, b))
    t = tt(mo(r) - mo(base))
    return round(t, 1), "합격" if w and t >= 2.9 else "단서" if w and t >= 2 else "둘 다 위" if w else "-"


def bull(m):
    """국면 '상승장' (지수 종가 > 200일선 and > 50일선) 날짜 Series. 미국 S&P500 / 코스피 / 코스닥."""
    c = B3.indices()[{"US": "GSPC", "KS": "KOSPI", "KQ": "KOSDAQ"}[m]]["Close"].astype(float).dropna()
    return (c > c.rolling(200).mean()) & (c > c.rolling(50).mean())


def live_trades(k, S, meta, old=False, ver="v6.4", stage=None, legacy=False):
    """지금 한국 개별주 규칙(v6.4. v6.3 은 코스닥도 위험 1~3 만, 기간 제한 없음)을 그 칸 돈으로 돌린 칸 수익. 미국은 참고용이 되기 전 규칙(v6.1).
    stage: True 면 신호일 그 칸 지수가 상승장일 때만 신규 매수. None(기본) = 실제 규칙 (미국은 config.US_BUY_ONLY_BULL, 한국은 없음).
    2026-12-26 사용자 지시: 개별주 백테스트에서 국면 규칙을 절대 빼지 않는다. 뺀 값은 stage=False 로 비교용으로만.
    지금 규칙은 live_engine 이 계산한다. 아래 본문은 옛 규칙(v6, v6.3)과 legacy=True (이전 계산 재현, 결론에 쓰지 말 것) 에만 쓰인다."""
    if not old and ver == "v6.4" and not legacy:
        import live_engine as LE
        return LE.live(k, S, stage)
    import audit_value as AV
    import reval as V
    import config as C
    m = "US" if k == "US" else "KR"
    if stage is None:
        stage = bool(C.US_BUY_ONLY_BULL) if (m == "US" and not old) else False
    T = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
    t = T[T["kind"].isin(["P", "B"])]
    for f in ((["등급C제외", "손익비3+", "cz1.77+"] + ([] if old else ["지수200일선위"])) if m == "US" else ["등급C제외", "수축8이하"]):
        t = t[V.FILT[f](t)]
    if stage:
        t = t[bull(k).reindex(t["sig_date"], method="ffill").fillna(False).values]
    if m == "US" and old:                                   # v6: SPY(배당 반영) 200일선 위
        y = V.index_tr("US")
        t = t[(y > y.rolling(200).mean()).reindex(t["sig_date"], method="ffill").values]
    if m == "KR":
        t = t[t["sym"].map(meta["market"]).eq({"KS": "KOSPI", "KQ": "KOSDAQ"}[k])]
        P = pickle.load(open(bt3.OUT / "pre_leader_KR.pkl", "rb"))
        g = P["F"]["변동성"].where(P["U"]).rank(axis=1, pct=True)
        i = g.index.searchsorted(t["sig_date"], side="right") - 1
        j = g.columns.get_indexer(t["sym"])
        z = np.where((i >= 0) & (j >= 0), g.values[np.maximum(i, 0), np.maximum(j, 0)], np.nan)
        if not old and (k == "KS" or ver == "v6.3"):
            t = t[z <= .6]
        if k == "KQ" and not old and ver != "v6.3":           # v6.4: 코스닥 지수 보유 기간에만
            t = t[S[k]["w"].reindex(t["entry_date"], method="ffill").fillna(0).values > 0]
    t = V.seq(t, "E5")
    t = t.assign(exit_date=t["d_E5"], exit_px=t["x_E5"])
    px = B3.us_full() if m == "US" else B3.kr_full()
    base = sleeve(S, k)
    ic = bt3._index_close(m).dropna()
    return AV.sim(m, t, px, ic, (1 + base).cumprod(), True, .01, 8)[0].pct_change().reindex(base.index).fillna(0), len(t)


def main(old=False):
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    S, meta = rules(old), B3.kr_meta()
    B = {k: sleeve(S, k) for k in S}
    base = account(B)
    hold = account({k: S[k]["i"] for k in S})
    daily = pd.DataFrame(B).loc["2005-06-01":].fillna(0).mean(axis=1)
    live, nt = dict(B), {}
    for k in ("KS", "KQ"):
        live[k], nt[k] = live_trades(k, S, meta, old)
    us_old, nt["US"] = live_trades("US", S, meta, old)
    if old:
        live["US"] = us_old
    rows = [{"계좌": "세 지수 그냥 보유", **f3(hold)}, {"계좌": "전체 규칙 · 지수만", **f3(base)}, {"계좌": " (이전 계산: 매일 1/3로 맞춤)", **f3(daily)}, {"계좌": "전체 규칙 + 미국·한국 개별주 (v6, 어제까지)" if old else "전체 규칙 + 한국 개별주 v6.4 = 지금 운영", **f3(account(live))}]
    for nm, r in ((" 코스피 개별주만 더함", {**B, "KS": live["KS"]}), (" 코스닥 개별주만 더함", {**B, "KQ": live["KQ"]}), (" 미국 개별주만 더함", {**B, "US": us_old})):
        rows.append({"계좌": nm, **f3(account(r))})
    for x, r in zip(rows[3:], (live, {**B, "KS": live["KS"]}, {**B, "KQ": live["KQ"]}, {**B, "US": us_old})):
        x["지수만 대비 t"], x["판정"] = verdict(account(r), base)
    print("거래 수", nt, "| 고물가 날 비율", {k: round(float(S[k]["hot"].mean()), 2) for k in S}, "| 평균 지수 비중", {k: round(float(S[k]["w"].mean()), 2) for k in S})
    print(pd.DataFrame(rows).fillna("").to_string(index=False))
    print("칸별 (지수로):", {NAME[k]: f3(B[k]) for k in B})
    y = pd.concat([hold, base, account(live)], axis=1)
    print("해마다 (보유/규칙/지금 운영 %):", {int(a): "/".join(f"{((1 + v.iloc[:, j]).prod() - 1) * 100:.0f}" for j in range(3)) for a, v in y.groupby(y.index.year)})

    # 방법들을 지수 자리에 (방법의 일별 수익은 규칙과 무관하므로 저장해 둔 것을 다시 씀)
    if old:
        return methods(S, B, base, pickle.load(open(bt3.OUT / "full_rules_methods.pkl", "rb")), True)
    import earn_pullback as EP
    import event_flow as EF
    import gate_trend as GT
    import pre_leader as PL
    import scenario_buy as SB
    Q = {"US": {}, "KS": {}, "KQ": {}}
    code = {"KS": set(meta.index[meta["market"] == "KOSPI"]), "KQ": set(meta.index[meta["market"] == "KOSDAQ"])}
    oj, op = EF.judge, PL.port
    cur = {}

    def rec(nm, r, *a, **k):
        Q[cur["k"]][nm] = r
        return oj(nm, r, *a, **k)

    def port(D_, score, mask, *a, **k):
        if cur.get("syms") is not None:
            mask = mask & pd.Series(mask.columns.isin(cur["syms"]), index=mask.columns)
        return op(D_, score, mask, *a, **k)
    EF.judge, PL.port = rec, port
    with contextlib.redirect_stdout(io.StringIO()):
        cur.update(k="US", syms=None)
        Q["US"].update(GT.main("US", free_only=True))
        EF.us()
        EP.main("US")
        Q["US"].update({f"실적 눌림 {a}": v for a, v in EP.REC.items() if a.startswith("D")})
        Q["US"].update({f"시나리오 {a}·{n}": r for (a, n), r in SB.run("US", 0)[1].items()})
        for k in ("KS", "KQ"):
            cur.update(k=k, syms=code[k])
            Q[k].update(GT.main("KR", syms=code[k], idx=S[k]["i"], free_only=True))
            EF.kr()
            Q[k].update({f"시나리오 {a}·{n}": r for (a, n), r in SB.run("KR", 0)[1].items()})
            mix = {}
            for off in (0, 5, 10, 15):
                P = pickle.load(open(bt3.OUT / (f"pre_leader_KR_{off}.pkl" if off else "pre_leader_KR.pkl"), "rb"))
                q = P["F"]["변동성"].where(P["U"]).rank(axis=1, pct=True)
                mix[off] = PL.port(P, P["rs"], P["U"] & P["lead"] & (q <= .6), 20, 3, .0025)[0]
            Q[k]["저위험 주도주 3개월 보유"] = pd.DataFrame(mix).mean(axis=1)
    pickle.dump(Q, open(bt3.OUT / "full_rules_methods.pkl", "wb"))
    methods(S, B, base, Q)


def methods(S, B, base, Q, old=False):
    n = 0
    for k in Q:
        rows = []
        for nm, r in Q[k].items():
            z = sleeve(S, k, r)
            a = account({**B, k: z})
            t, v = verdict(a, base)
            rows.append({"방법": nm, "전체 계좌 10~17": f3(a)["2010~17"], "18~26": f3(a)["2018~26"], "t": t, "판정": v, "그 칸만 10~17": f3(z)["2010~17"], "칸 18~26": f3(z)["2018~26"]})
        n += len(rows)
        print(f"\n===== {NAME[k]} 칸의 지수 자리에 넣으면 | 비교: 전체 계좌 {f3(base, PER)}, 칸 {f3(B[k], PER)}")
        print(pd.DataFrame(rows).to_string(index=False))
    rows = []
    for nm in [x for x in Q["KS"] if x[:2] in ("T1", "T2", "T3", "T4", "T5")]:
        a = account({k: sleeve(S, k, Q[k][nm]) for k in Q})
        t, v = verdict(a, base)
        rows.append({"방법": nm, **f3(a), "t": t, "판정": v})
        n += 1
        if old:
            a = account({k: sleeve(S, k, Q[k][nm], True) for k in Q})
            t, v = verdict(a, base)
            rows.append({"방법": "   〃 (2배인 날은 지수 유지)", **f3(a), "t": t, "판정": v})
            n += 1
    print("\n===== 세 칸 모두 주도주 추세추종 (사용자 제안을 전체 규칙으로)")
    print(pd.DataFrame(rows).to_string(index=False))
    print("시험한 조합", n)


if __name__ == "__main__":
    main("v6" in sys.argv[1:])
