"""재검증 (2026-12-24 시작): 실제 운영 방식(매일 신호)으로 개별주 규칙을 처음부터 다시 시험.
python research/reval.py build   -> 모든 신호 표 생성
python research/reval.py test    -> 아래 계획대로 판정

===== 결과를 보기 전에 고정한 계획 =====
신호: 매일. 추세 조건 + RS 80. 거래대금 하한은 bt3 와 같은 시대 보정. 상장폐지 포함(한국), 미국은 현재 상장 종목(생존 편향 -> 절대 수익은 과대).
묶음(진입 방식)
  M0 기준선: 피벗·베이스 조건 없이, 추세+RS80 을 새로 만족한 다음 날 시가 매수, 손절 -8%  ('주도주를 그냥 사기')
  P  돌파 전(피벗 3% 이내)에서 피벗 +0.2% 주문, 5일 유효
  B  이미 돌파(피벗 +5% 이내)한 종목 (지금 '매수 검토')
청산: E1(50일선 이탈), E5(거래량 실린 50일선, 현재), E100(100일선 이탈). 손절 공통.
필터 후보 (이 목록 밖은 시험하지 않음):
  등급C제외, 손익비3+, cz1.77+, 수축8이하, RS90+, 거래량조용, 지수200일선위, ATR낮음(중앙값 아래), 52주고가5%이내
기간: 학습 1995~2009 / 검증 2010~2017 / 시험 2018~2026.  고르기는 학습만. 검증은 통과 확인, 시험은 마지막에 한 번.
고르는 절차: 묶음(P 또는 P+B)·청산을 학습에서 정하고, 필터는 '하나씩 추가'로 학습에서 거래당 지수 초과수익의 월 t 가 2 이상 좋아지는 것만 최대 3개.
통과 기준 (모두 만족해야 '유효')
  1) 거래당 지수 대비 초과수익이 검증·시험 모두 양수이고, 합친 구간 월 군집 t >= 2
  2) 다섯 요일 중 4개 이상에서 검증+시험 초과수익 양수
  3) 종목을 무작위 절반으로 나눠도 양쪽 모두 양수
  4) 계좌: 유휴금을 지수에 두고 (1회 리스크 1% 와 0.5%, 최대 8종목) 검증·시험 모두 샤프가 지수만보다 높음
  5) 기준선 M0 보다 나음 (아니면 피벗·베이스 분석은 필요 없음)
지금 규칙(미국 v6.1, 한국 v6)도 같은 표로 채점해 나란히 적는다.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import bt3
from backtest import COST, indicators
from bt2 import MIN_VAL

PER = {"학습": ("1995-01-01", "2009-12-31"), "검증": ("2010-01-01", "2017-12-31"), "시험": ("2018-01-01", "2026-12-31")}


def exits(a, j, p, s):
    """E1/E5/E100 을 한 번에. 반환 {규칙: (가격, 인덱스)}"""
    o, l, c, s50, s100, v, v50 = a["o"], a["l"], a["c"], a["s50"], a["s100"], a["v"], a["vol50"]
    n, res = len(c), {}
    end = min(n, j + 500)
    for k in range(j, end):
        x = None
        if k > j and o[k] <= s:
            x = (o[k], k)
        elif l[k] <= s:
            x = (s, k)
        if x:
            for r in ("E1", "E5", "E100"):
                res.setdefault(r, x)
            break
        if k > j and k + 1 < n:
            y = (o[k + 1], k + 1)
            if c[k] < s50[k]:
                res.setdefault("E1", y)
                if v[k] >= v50[k]:
                    res.setdefault("E5", y)
            if c[k] < s100[k]:
                res.setdefault("E100", y)
        if len(res) == 3:
            break
    k = min(n - 1, j + 499)
    for r in ("E1", "E5", "E100"):
        res.setdefault(r, (c[k], k))
    return res


def one(args):
    import analysis as A
    sym, mkt, df, rs, reg, ix = args
    x = indicators(df)
    x["s100"] = x["c"].rolling(100).mean()
    a = {k: x[k].values for k in x.columns}
    dates = x.index
    n = len(x)
    rsv, rg = rs.reindex(dates).values, reg.reindex(dates).ffill().values
    iv = ix.reindex(dates).ffill().values
    start = dates.searchsorted(pd.Timestamp("1994-12-01"))
    out, prev = [], False
    for i in range(max(260, start), n - 2):
        on = bool(a["tt"][i] and rsv[i] >= 80)
        fresh, prev = on and not prev, on
        if not on:
            continue
        sl = slice(i - 129, i + 1)
        rows = []
        if fresh:
            p = a["o"][i + 1]
            rows.append(("M0", i + 1, p, p * 0.92, {}))
        b = A.analyze_base_arr(a["h"][sl], a["l"][sl], a["c"][sl], a["v"][sl], a["atrp"][i])
        if b is not None and b["state"] in ("피벗 근접", "돌파", "돌파(거래량 약함)"):
            r = A.risk_reward(b, None, a["hist"][i], cap=False)
            e, s = r["entry"], r["stop"]
            if 0 < s < e:
                for j in range(i + 1, min(n, i + 6)):
                    if a["o"][j] > e * 1.03:
                        break
                    p = a["o"][j] if a["o"][j] >= e else e if a["h"][j] >= e else None
                    if p is not None:
                        if p > s * 1.005:
                            v = a["v"][i - 49:i + 1]
                            rows.append(("P" if b["state"] == "피벗 근접" else "B", j, p, s,
                                         dict(gradeC=A.grade(b) == "C", rr=r["rr"], cz=b["cz"], lc=b["contractions"][-1], vr5=v[-5:].mean() / v.mean() if v.mean() > 0 else np.nan,
                                              piv=b["pivot"], vol_ok=b["state"] == "돌파")))
                        break
        for kind, j, p, s, f in rows:
            if not (p > 0 and s > 0):
                continue
            rec = dict(kind=kind, market=mkt, sym=sym, i=i, sig_date=dates[i], entry_date=dates[j], rs=rsv[i], regime=rg[i], atrp=a["atrp"][i],
                       hi52=a["c"][i] / a["h"][i - 251:i + 1].max(), entry_px=p, stop=s, stop_pct=1 - s / p, **f)
            for r, (xp, k) in exits(a, j, p, s).items():
                rec[f"x_{r}"], rec[f"k_{r}"], rec[f"d_{r}"] = xp, k, dates[k]
                rec[f"ret_{r}"] = xp / p - 1 - COST[mkt]
                # 같은 기간 지수(진입 전날 종가 ~ 청산일 종가; 거래는 장중이라 하루 오차)
                rec[f"ex_{r}"] = rec[f"ret_{r}"] - (iv[k] / iv[j - 1] - 1)
            out.append(rec)
    return out


def index_tr(m):
    """지수 배당 포함(가능한 구간), 그 전은 지수 + 배당 연 1.8%(미국)/1.5%(한국) 근사."""
    import yfinance as yf
    from pathlib import Path
    f = Path("data/bt/reval_tr.pkl")
    if not f.exists():
        yf.download(["SPY", "069500.KS"], start="1993-01-01", auto_adjust=True, progress=False)["Close"].to_pickle(f)
    y = pd.read_pickle(f)["SPY" if m == "US" else "069500.KS"].dropna()
    ic = bt3._index_close(m).dropna()
    r = ic.pct_change().fillna(0) + (0.018 if m == "US" else 0.015) / 252
    yr = y.pct_change().reindex(ic.index)
    return (1 + yr.where(yr.notna(), r)).cumprod()


def build():
    import bt3_data as B3
    for m in ("US", "KR"):
        t0 = time.time()
        px = B3.us_full() if m == "US" else B3.kr_full()
        c = bt3._index_close(m)
        reg, tr = (c > c.rolling(200).mean()).astype(float), index_tr(m)
        close = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32")
        dv = (close * pd.DataFrame({s: d["Volume"] for s, d in px.items()}).astype("float32")).rolling(20, min_periods=15).mean()
        med = dv.median(axis=1).rolling(250, min_periods=20).mean()
        ok = dv.ge(MIN_VAL[m] * (med / med.iloc[-250:].mean()).clip(upper=1.0), axis=0)
        raw = (0.4 * (close / close.shift(63) - 1) + 0.2 * (close / close.shift(126) - 1) + 0.2 * (close / close.shift(189) - 1) + 0.2 * (close / close.shift(252) - 1)).where(ok)
        pct = raw.rank(axis=1, pct=True) * 100
        pct[raw.notna().sum(axis=1) < 30] = np.nan
        jobs = [(s, m, d, pct[s].dropna(), reg, tr) for s, d in px.items() if pct[s].max() >= 80]
        del close, dv, ok, raw, pct
        rows = []
        with ProcessPoolExecutor(max_workers=10) as ex:
            for r in ex.map(one, jobs, chunksize=8):
                rows += r
        t = pd.DataFrame(rows)
        t.to_pickle(bt3.OUT / f"reval_{m}.pkl")
        print(m, t["kind"].value_counts().to_dict(), f"{time.time() - t0:.0f}s", flush=True)


FILT = {
    "등급C제외": lambda t: t["gradeC"] == False,  # noqa: E712
    "손익비3+": lambda t: t["rr"] >= 3,
    "cz1.77+": lambda t: t["cz"] >= 1.77,
    "수축8이하": lambda t: t["lc"] <= 8,
    "RS90+": lambda t: t["rs"] >= 90,
    "거래량조용": lambda t: t["vr5"] < 1,
    "지수200일선위": lambda t: t["regime"] == 1,
    "ATR낮음": lambda t: t["atrp"] < t["atrp_med"],
    "52주고가5%이내": lambda t: t["hi52"] >= 0.95,
}


def seq(t, ex, dedupe=True):
    """실제 운영처럼: 보유 중이면 새 신호 없음, 최근 60거래일 안 같은 자리(진입 2%·손절 0.5%)는 한 번만."""
    keep = []
    c = {k: t[k].values for k in ("sym", "i", "entry_px", "stop")}
    kx = t[f"k_{ex}"].values
    cur, blk, seen = None, -1, []
    for n in range(len(t)):
        if c["sym"][n] != cur:
            cur, blk, seen = c["sym"][n], -1, []
        i = c["i"][n]
        if i <= blk:
            continue
        e, s = c["entry_px"][n], c["stop"][n]
        if dedupe:
            seen = [z for z in seen if i - z[0] <= 60]
            if any(abs(z[1] / e - 1) < 0.02 or abs(z[2] / s - 1) < 0.005 for z in seen):
                continue
            seen.append((i, e, s))
        keep.append(n)
        blk = kx[n]
    return t.iloc[keep]


def ct(x, d):
    """평균과 월 군집 t"""
    x = np.asarray(x, float)
    if len(x) < 20:
        return np.nan, np.nan
    e = pd.Series(x - x.mean()).groupby(pd.DatetimeIndex(d).to_period("M")).sum()
    return x.mean(), x.mean() / (np.sqrt((e ** 2).sum()) / len(x))


def per(t, p):
    lo, hi = PER[p] if p in PER else ("2010-01-01", "2026-12-31")
    return t[(t["sig_date"] >= lo) & (t["sig_date"] <= hi)]


def acct(m, t, ex, px, ic, tr):
    import audit_value as AV
    q = t.assign(exit_date=t[f"d_{ex}"], exit_px=t[f"x_{ex}"])
    out = {}
    for rk in (0.01, 0.005):
        eq, _ = AV.sim(m, q, px, ic, tr, True, rk, 8)
        out[rk] = {p: bt3.metrics(eq.loc[PER[p][0]:PER[p][1]]) for p in ("검증", "시험")}
    base = {p: bt3.metrics(tr.loc[PER[p][0]:PER[p][1]]) for p in ("검증", "시험")}
    return out, base


def judge(m, name, T, kinds, fs, ex, ctx, m0):
    px, ic, tr = ctx
    raw = T[T["kind"].isin(kinds)]
    for f in fs:
        raw = raw[FILT[f](raw)]
    t = seq(raw, ex, kinds != ("M0",))
    r = {"규칙": name}
    ok = {}
    for p in ("학습", "검증", "시험"):
        q = per(t, p)
        a, b = ct(q[f"ex_{ex}"], q["entry_date"])
        r[p] = f"{a * 100:+.2f}% t{b:+.1f} [{len(q)}]"
        ok[p] = a > 0
    q = per(t, "합")
    a, b = ct(q[f"ex_{ex}"], q["entry_date"])
    r["검증+시험"] = f"{a * 100:+.2f}% t{b:+.1f}"
    c1 = ok["검증"] and ok["시험"] and b >= 2
    wd = []
    for w in range(5):
        z = per(seq(raw[raw["sig_date"].dt.weekday == w], ex, kinds != ("M0",)), "합")
        wd.append(z[f"ex_{ex}"].mean() * 100)
    r["요일별(월~금)"] = "/".join(f"{x:+.1f}" for x in wd)
    c2 = sum(x > 0 for x in wd) >= 4
    rng, sy, h = np.random.default_rng(0), q["sym"].unique(), 0
    for k in range(50):
        s1 = set(rng.permutation(sy)[:len(sy) // 2])
        z = q["sym"].isin(s1)
        h += (q[z][f"ex_{ex}"].mean() > 0) and (q[~z][f"ex_{ex}"].mean() > 0)
    r["절반 모두 +"] = f"{h * 2}%"
    c3 = h >= 45
    ac, base = acct(m, t, ex, px, ic, tr)
    r["계좌1% 검증/시험"] = " / ".join(f"{ac[0.01][p]['연수익%']:.1f}%·{ac[0.01][p]['샤프']:.2f}" for p in ("검증", "시험"))
    r["계좌0.5%"] = " / ".join(f"{ac[0.005][p]['연수익%']:.1f}%·{ac[0.005][p]['샤프']:.2f}" for p in ("검증", "시험"))
    c4 = any(all(ac[k][p]["샤프"] > base[p]["샤프"] for p in base) for k in ac)
    c5 = m0 is None or a > m0
    r["1초과 2요일 3절반 4계좌 5기준선"] = "".join("O" if c else "X" for c in (c1, c2, c3, c4, c5))
    return r, a, base


def test():
    import bt3_data as B3
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    for m in ("US", "KR"):
        T = pd.read_pickle(bt3.OUT / f"reval_{m}.pkl").sort_values(["sym", "i"]).reset_index(drop=True)
        med = T[T["kind"] != "M0"].groupby("sig_date")["atrp"].median().rolling(250, min_periods=60).median()
        T["atrp_med"] = T["sig_date"].map(med)
        px = B3.us_full() if m == "US" else B3.kr_full()
        px = {s: px[s] for s in T["sym"].unique()}
        ctx = (px, bt3._index_close(m), index_tr(m))
        print(f"\n{'=' * 24} {m}")
        # 1) 학습에서 묶음·청산 고르기
        best, rows = None, []
        for kinds in (("P",), ("P", "B"), ("M0",)):
            for ex in ("E1", "E5", "E100"):
                q = per(seq(T[T["kind"].isin(kinds)], ex, kinds != ("M0",)), "학습")
                a, b = ct(q[f"ex_{ex}"], q["entry_date"])
                rows.append({"진입": "+".join(kinds), "청산": ex, "학습 초과": f"{a * 100:+.2f}%", "t": round(b, 1), "거래": len(q)})
                if kinds != ("M0",) and (best is None or b > best[0]):
                    best = (b, kinds, ex)
        print("학습 구간(1995~2009) 진입·청산 비교 (필터 없음)")
        print(pd.DataFrame(rows).to_string(index=False))
        _, kinds, ex = best
        # 2) 필터 하나씩 추가: 학습에서 통과-탈락 차이의 t >= 2 중 가장 큰 것, 최대 3개
        fs = []
        print(f"고른 것: 진입 {'+'.join(kinds)}, 청산 {ex}. 필터 추가 과정:")
        while len(fs) < 3:
            raw = T[T["kind"].isin(kinds)]
            for f in fs:
                raw = raw[FILT[f](raw)]
            sc = {}
            for f in FILT:
                if f in fs:
                    continue
                z = FILT[f](raw)
                A_, B_ = per(seq(raw[z], ex), "학습"), per(seq(raw[~z], ex), "학습")
                (a, ta), (b, tb) = ct(A_[f"ex_{ex}"], A_["entry_date"]), ct(B_[f"ex_{ex}"], B_["entry_date"])
                if np.isfinite(ta) and np.isfinite(tb) and len(A_) >= 100:
                    sc[f] = ((a - b) / np.sqrt((a / ta) ** 2 + (b / tb) ** 2), a * 100, b * 100)
            s = pd.Series({k: v[0] for k, v in sc.items()}).sort_values(ascending=False)
            print("   ", {k: f"{v:+.1f}" for k, v in s.items()})
            if not len(s) or s.iloc[0] < 2:
                break
            fs.append(s.index[0])
        print("   최종 필터:", fs or "없음")
        # 3) 판정
        rows = []
        r, m0, base = judge(m, f"기준선 M0 {ex} (그냥 주도주 사기)", T, ("M0",), [], ex, ctx, None)
        rows.append(r)
        now = ["등급C제외", "손익비3+", "cz1.77+", "지수200일선위"] if m == "US" else ["등급C제외", "수축8이하"]
        for nm, k, f, x in (("새로 고른 규칙", kinds, fs, ex), ("필터 없음", kinds, [], ex), ("지금 규칙 (돌파 포함)", ("P", "B"), now, "E5"), ("지금 규칙 (돌파 전만)", ("P",), now, "E5")):
            rows.append(judge(m, nm, T, k, f, x, ctx, m0)[0])
        print("\n판정 (거래당 지수 대비 초과수익 %, 월 군집 t, [거래수])")
        print(pd.DataFrame(rows).to_string(index=False))
        print("지수만:", {p: f"{v['연수익%']:.1f}% ({v['MDD%']:.0f}%) 샤프 {v['샤프']:.2f}" for p, v in base.items()})


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else test()
