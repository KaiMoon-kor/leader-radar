"""지수 배분 규칙 점검: 고를 때 쓰지 않은 기간과 달력 규칙 제거. python research/alloc_check.py
 1) 2005~ (고른 기간): 달력 규칙(홀수해 2배, 짝수해 1~9월 축소, 코스닥 계절)을 빼면
 2) 2005 이전 (고를 때 안 본 기간, 가격지수·대피는 연 3% 현금으로 단순화, VIX 단계 제외): 달력 규칙이 통했나
 3) 홀수해/짝수해 이름을 무작위로 섞은 1,000번과 비교 (2005~)
"""
import contextlib
import io

import numpy as np
import pandas as pd

import bt3_data as B3
from beat_index import met

with contextlib.redirect_stdout(io.StringIO()):
    import bt_mkt_alloc as MA
F, D, K = MA.F, MA.D, MA.K
f3 = lambda r: "-" if met(r) is None else "{:5.1f}% ({:.0f}%) {:.2f}".format(*[a * b for a, b in zip(met(r), (100, 100, 1))])
P = [("2005~09", "2005-06", "2009"), ("2010~17", "2010", "2017"), ("2018~26", "2018", "2026"), ("전체", "2005-06", "2026")]


_C = {}


def setup(m):
    if m not in _C:
        cal, risk, shelter, above, vix, v3, rv = D.setup(m)
        th = F.D4.thrust_series(cal).shift(1).fillna(False).values if m == "US" else np.zeros(len(cal), bool)
        ir = D.BP.index_tr(m).reindex(cal).ffill().pct_change().fillna(0)
        _C[m] = cal, risk, shelter, above, vix, v3, th, ir
    return _C[m]


def parts(odd, cal_rule=True):
    """세 칸 수익. odd(연도)->bool 홀수해 취급 여부"""
    out = {}
    for m in ("US", "KR"):
        cal, risk, shelter, above, vix, v3, th, ir = setup(m)
        fr = D.px["KRW=X"].reindex(cal).ffill().pct_change().fillna(0)
        lev = 2 * ir - 0.01 / 252
        r2 = (1 + lev) * (1 + fr) - 1 if m == "US" else lev
        yr = np.array([1 if odd(y) else 2 for y in cal.year])           # engine 은 yr%2 만 봄
        mo = cal.month.values
        use = dict(a=True, b=True, c=m == "KR", d=False, e=m == "US", f=cal_rule, g=False)
        if m == "KR":
            use["f"] = False
        w, L = F.engine(above, vix.values, v3.values, th, yr, mo, use)
        if m == "KR" and cal_rule:
            w = np.where((yr % 2 == 0) & (mo <= 9), w * 0.5, w)
        out[m] = pd.Series(w * np.where(L >= 2, r2, risk) + (1 - w) * shelter.values, index=cal)
    cal = K.cal
    yo = np.array([odd(y) for y in cal.year])
    if cal_rule:
        w = (np.asarray(K.season) & ~(~yo & (cal.month.values <= 9))).astype(float)
        on = np.where(yo, K.lev2, K.ir)
    else:
        q = B3.indices()["KOSDAQ"]["Close"].astype(float)
        w = (q > q.rolling(200).mean()).shift(1).reindex(cal).fillna(False).astype(float).values
        on = np.asarray(K.ir)
    out["KQ"] = pd.Series(w * on + (1 - w) * np.asarray(K.shelter), index=cal)
    d = pd.DataFrame(out)
    return d.loc["2005-06-01":].fillna(0)


def main():
    pd.set_option("display.width", 250)
    ix = B3.indices()
    real, nocal = parts(lambda y: y % 2 == 1), parts(lambda y: y % 2 == 1, False)
    us = (1 + D.BP.index_tr("US").pct_change()) * (1 + D.px["KRW=X"].reindex(D.BP.index_tr("US").index).ffill().pct_change().fillna(0)) - 1
    hold = pd.DataFrame({"US": us, "KR": ix["KOSPI"]["Close"].astype(float).pct_change(), "KQ": ix["KOSDAQ"]["Close"].astype(float).pct_change()}).reindex(real.index).fillna(0)
    rows = []
    for k, n in (("US", "미국"), ("KR", "코스피"), ("KQ", "코스닥"), (None, "합친 1/3씩")):
        g = lambda d: d.mean(axis=1) if k is None else d[k]
        for nm, d in (("지금 규칙", real), ("달력 규칙 뺌", nocal), ("그냥 보유", hold)):
            rows.append({"칸": n, "방식": nm, **{pn: f3(g(d).loc[a:b]) for pn, a, b in P}})
    print("1) 2005~ 연수익 (최대낙폭) 샤프")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n2) 2005년 이전 (규칙을 고를 때 안 본 기간)")
    rows = []
    rf = 0.03 / 252
    for key, n, eras in (("GSPC", "미국", [("1951", "1977"), ("1978", "2004")]), ("KOSPI", "코스피", [("1991", "2004")]), ("KOSDAQ", "코스닥", [("1998", "2004")])):
        c = ix[key]["Close"].astype(float)
        r = c.pct_change().fillna(0)
        up = (c > c.rolling(200).mean()).shift(1).fillna(False).astype(bool)
        odd = pd.Series(c.index.year % 2 == 1, index=c.index)
        mo = c.index.month
        for a, b in eras:
            if key == "GSPC":
                rule, base = np.where(up, np.where(odd, 2 * r - rf - 0.0001, r), rf), np.where(up, r, rf)
                flip = np.where(up, np.where(~odd, 2 * r - rf - 0.0001, r), rf)
            elif key == "KOSPI":
                h = np.where(~odd & (mo <= 9), 0.5, 1.0)
                h2 = np.where(odd & (mo <= 9), 0.5, 1.0)
                rule, base, flip = np.where(up, h * r + (1 - h) * rf, rf), np.where(up, r, rf), np.where(up, h2 * r + (1 - h2) * rf, rf)
            else:
                se = np.isin(mo, [11, 12, 1, 2, 3, 4])
                f = lambda o: np.where(se & ~(~o & (mo <= 9)), np.where(o, 2 * r - rf - 0.0001, r), rf)
                rule, base, flip = f(odd.values), np.where(up, r, rf), f(~odd.values)
            s = lambda x: f3(pd.Series(x, index=c.index).loc[a:b])
            rows.append({"칸": n, "기간": f"{a}~{b}", "지금 달력 규칙": s(rule), "홀짝 뒤집기": s(flip), "달력 없이 200일선만": s(base), "그냥 보유": s(r)})
    print(pd.DataFrame(rows).to_string(index=False))
    rng = np.random.default_rng(0)
    ys = np.arange(2003, 2028)
    act = met(real.mean(axis=1))
    sh = []
    for _ in range(300):
        o = set(rng.permutation(ys)[:len(ys) // 2 + 1])
        sh.append(met(parts(lambda y: y in o).mean(axis=1))[0])
    print(f"\n3) 좋은 해/나쁜 해 이름을 무작위로 정한 300번: 연수익 중앙값 {np.median(sh) * 100:.1f}%, 상위 5% {np.percentile(sh, 95) * 100:.1f}%, 실제 홀짝 규칙 {act[0] * 100:.1f}%, 달력 없음 {met(nocal.mean(axis=1))[0] * 100:.1f}%")


if __name__ == "__main__":
    main()
