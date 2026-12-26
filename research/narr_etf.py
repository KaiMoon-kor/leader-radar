"""당시의 내러티브 명단으로 상승장 내러티브 매매 (narr_bull.py 다음 단계, 2026-12-26). python research/narr_etf.py fetch | test

===== 결과를 보기 전에 고정 =====
왜: narr_bull 에서 '미리 알았다면' (나중에 붙인 이름표) 만 +0.35R t 4.4 였는데, 그 명단은 성공해서 알려진 것뿐이다.
    테마 ETF 는 그때 유행한 내러티브를 그때 날짜로 남긴 기록이고 실패한 것(대마초, 메타버스, 3D 프린팅, 재택근무, 수소, 친환경 ...)도 들어 있다.
명단: 아래 LIST (결과를 보지 않고 아는 테마 ETF 를 모두 적음. 일반 업종 ETF 는 뺌). 상장일 = 야후 첫 시세일. 야후에 없는(상장폐지) 것은 못 넣음 -> 결과가 조금 좋게 나올 수 있음.
내러티브 종목 = 직전 월말, 최근 120일 시장 대비 수익이 살아 있는 테마 ETF 하나 이상과 상관 0.4 이상 (ETF 시세 100일 이상).
살아 있는 = 상장 뒤 24개월까지 (기본). N8 = 그중 ETF 의 6개월 수익이 지수보다 높은 것만 (이야기가 통하고 있을 때).
비교·표본·계좌는 narr_bull.py 와 같음 (상승장, 같은 달, 넓은 신호 / 지금 신호). 이 정의로는 다듬지 않으므로 2006~26 전체를 봄.
합격 = N7 또는 N8 이 넓은 신호에서 합친 t >= 2 (2가지를 보므로 2~2.3 은 단서), 두 시장 이상 플러스, 표본 적절, 앞(~2015)·뒤(2016~) 모두 플러스, 계좌에서 '지금 운영'보다 두 기간 모두 연수익·샤프 높고 t >= 2
민감도 (판정에 안 씀): 상관 0.3·0.5, 기간 12·36개월·끝없이
"""
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
LIST = {
    "US": """TAN FAN ICLN PBW QCLN PBD GRID NLR URA URNM NUKZ LIT REMX COPX SLX MOO PHO CGW FIW KROP VEGI SOCL SKYY CLOU WCLD HACK CIBR BUG IHAK ROBO BOTZ ROBT ARKQ AIQ CHAT IRBO THNQ WTAI IGPT
 ARKK ARKG ARKW ARKF ARKX GNOM IDNA HELX EDOC PRNT BLOK BLCN LEGR BITQ DAPP WGMI FINX IPAY TPAY IBUY ONLN EBIZ HERO ESPO NERD GAMR BETZ BJK JETS AWAY MJ YOLO MSOS CNBS POTX TOKE THCX DRIV KARS IDRV HAIL
 HYDR HDRO METV VERS FIVG NXTG SNSR SRVR VPN DTCR WFH SUBZ UFO ROKT ITA PPA SHLD PAVE IFRA ITB XHB XBI SBIO BBH PBE CRAK FRAK PSCE KOMP MOON DTEC TINY QTUM OZEM THNR CNCR LNGR AGNG OLED PSY SPAK SPCX CARZ CUT WOOD KWEB EMQQ FDN PNQI PSJ IGV SMH SOXX XSD""",
    "KR": """091160 091230 091170 091180 098560 102960 117460 117680 117700 139220 139230 139240 139250 139260 139270 140700 140710 143860 157490 157500 228790 228800 228810 227540 227550 227560 244580 261060 261070
 266360 266370 266390 266410 266420 300610 300640 300950 305540 305720 315270 364970 364980 364990 365000 365040 367760 367770 371450 371460 377990 381170 385510 385520 387280 394660 394670 395150 395160 395270 395280 395290
 396500 396510 396520 400970 401170 401470 404120 407820 407830 410870 412570 413930 421320 422420 433500 434730 441540 445150 445290 449450 455850 455860 457990 459790 460850 461950 462010 462330 462900 463250 464600 464610 465330 465350
 466920 466930 466940 469070 469150 469170 471760 471990 474590 475300 475310 475380 476260 479850 480020 483020 483320 487240 487230 490480 491820 494310 494670 495710""",
}
# 이름을 확인하고 뺀 것 (결과 전): 일반 업종·지수, 해외 종목, 레버리지·인버스, 종목 코드가 다른 상품으로 바뀐 것
DROP = {
    "US": "SPCX FIVG TPAY VERS NERD THNR",
    "KR": """091160 091170 091180 091230 102960 117460 117680 117700 139220 139230 139240 139250 139260 139270 140700 140710 143860 157490 157500 227540 227550 227560 261060 261070 266360 266370 266390 266410 266420 315270
 365040 371450 371460 381170 394660 394670 396510 396520 407830 412570 413930 459790 460850 462330 465350 466940 469170 475380 480020 483320 487230 494310""",
}
F = "data/bt/theme_etf.pkl"


def fetch():
    import yfinance as yf
    out = {}
    for m, s in LIST.items():
        q = sorted(set(s.split()))
        t = q if m == "US" else [x + ".KS" for x in q]
        c = yf.download(t, start="1998-01-01", auto_adjust=True, progress=False, threads=True)["Close"].dropna(how="all", axis=1)
        out[m] = c
        fd = c.apply(lambda x: x.first_valid_index())
        print(m, "명단", len(q), "시세 있음", c.shape[1], "| 해마다 상장", fd.dt.year.value_counts().sort_index().to_dict())
        print("  시세 없음:", [x for x in t if x not in c.columns])
    pd.to_pickle(out, F)


def member(m, months=24, thr=.4):
    """{월: DataFrame(종목, [n7, n8])} 최대 상관이 thr 이상인가"""
    from bt2 import MIN_VAL
    import live_engine as LE
    px, E = LE.PX[m], pd.read_pickle(F)[m]
    E = E.drop(columns=[c for c in E if c.replace(".KS", "") in DROP[m].split()])
    fr = lambda c: pd.DataFrame({s: d[c] for s, d in px.items()}).astype("float32").loc["2004":]
    c = fr("Close")
    dv = (c * fr("Volume")).rolling(20, min_periods=15).mean()
    med = dv.median(axis=1).rolling(250, min_periods=20).mean()
    ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0) & c.notna()
    r = np.log(c / c.shift(1)).clip(-.35, .35)
    mk = r.where(ok).mean(axis=1)
    e0 = E.reindex(c.index)
    er = np.log(e0 / e0.shift(1)).sub(mk, axis=0)
    ix = LE.CLOSE["US" if m == "US" else "KS"].reindex(c.index, method="ffill")
    strong = (e0 / e0.shift(126)).gt(ix / ix.shift(126), axis=0)
    born = E.apply(lambda x: x.first_valid_index())
    res, me, out = r.sub(mk, axis=0).values, c.index.to_series().groupby(c.index.to_period("M")).max(), {}
    for p, d in me.items():
        i = c.index.get_loc(d)
        if i < 130:
            continue
        a = er.iloc[i - 119:i + 1]
        live = [k for k in E if born[k] <= d <= born[k] + pd.DateOffset(months=months) and a[k].notna().sum() >= 100]
        x = res[i - 119:i + 1]
        u = np.where(ok.values[i] & (np.isfinite(x).sum(0) >= 100))[0]
        o = np.zeros((len(u), 2))
        if live:
            z = lambda q: (lambda y: (y - y.mean(0)) / (y.std(0) + 1e-9))(np.nan_to_num(q))
            q = z(x[:, u]).T @ z(a[live].values) / 120
            o[:, 0] = q.max(1)
            st = strong.loc[d, live].values.astype(bool)
            o[:, 1] = q[:, st].max(1) if st.any() else 0
        out[p] = pd.DataFrame(o, index=c.columns[u], columns=["n7", "n8"])
        out[p]["live"] = len(live)
    f = pd.concat(out)
    f.index.names = ["m", "sym"]
    return f


def test():
    import narr_bull as N
    from concurrent.futures import ThreadPoolExecutor
    V = [(24, .4), (24, .3), (24, .5), (12, .4), (36, .4), (999, .4)]
    M = {}
    with ThreadPoolExecutor(4) as ex:
        for k, v in zip([(m, n) for m in ("US", "KR") for n in (12, 24, 36, 999)], ex.map(lambda a: member(*a), [(m, n) for m in ("US", "KR") for n in (12, 24, 36, 999)])):
            M[k] = v
    for m in ("US", "KR"):
        g = M[(m, 24)]["live"].groupby("m").first()
        print(m, "살아 있는 테마 ETF 수(해마다 6월):", {int(p.year): int(x) for p, x in g.items() if p.month == 6}, "| 해당 종목 비율", round(float((M[(m, 24)]["n7"] >= .4).mean()), 3))

    def fn(c, months, thr):
        def f(t):
            m = "US" if t["market"].iloc[0] == "US" else "KR"
            a = M[(m, months)].reindex(pd.MultiIndex.from_arrays([t["mo"] - 1, t["sym"]]))
            on = (a["live"] > 0).values & a[c].notna().values
            return pd.Series(np.where(on, a[c].values >= thr, np.nan), t.index)
        return f
    for w in (True, False):
        T = N.tables(w)
        rows = []
        for c, nm in (("n7", "N7 테마 ETF 종목"), ("n8", "N8 그중 강한 테마")):
            for mo, th in V if w else V[:1]:
                for a, b in (("2006", "2015"), ("2016", "2026"), ("2006", "2026")) if (mo, th) == V[0] else (("2006", "2026"),):
                    rows.append({"정의": nm, "개월": mo, "상관": th, "구간": f"{a}~{b}", **N.score(T, fn(c, mo, th), a, b)})
            rows.append({"정의": nm, "개월": 24, "상관": .4, "구간": "상승장 아님", **N.score(T, fn(c, 24, .4), "2006", "2026", False)})
        print(f"\n===== {'넓은 신호' if w else '지금 신호'} · 상승장 안, 같은 달, 있음 - 없음")
        print(N.show(pd.DataFrame(rows)))
    for c in ("n7", "n8"):
        print("\n===== 전체 규칙 계좌:", c)
        N.acct(fn(c, 24, .4))


if __name__ == "__main__":
    {"fetch": fetch, "test": test}[sys.argv[1]]()
