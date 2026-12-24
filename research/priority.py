"""후보 우선순위 연구: 같은 시기에 경쟁하는 후보 중 무엇을 먼저 볼까. python research/priority.py [US|KR]

결과를 보기 전에 고정한 것
- 비교 단위: 신호일이 같은 2주(달력) 안의 후보 묶음 (2건 이상). 묶음 안 순위(0~1)와 묶음 평균을 뺀 R 을 비교 -> 시장 환경 효과 제거
- 기준과 방향(논리):
  resil  조정에 강함: 최근 63일 중 지수가 내린 날의 평균 초과수익 (기관이 안 파는 종목)      높을수록
  ddres  지수 126일 고점 이후 지수 대비 초과수익                                                높을수록
  rsl_p  RS선(주가/지수) 52주 고점 근접                                                       높을수록
  dvp    그날 전 종목 중 거래대금 백분위 (기관이 사고팔 수 있는 크기)                            높을수록
  sec    업종 6개월 상대수익 순위 (현재 업종 분류 -> 약간의 미래 정보)                          높을수록
  rs     현재 백테스트의 순서                                                                   높을수록
  near   피벗까지 가까움                                                                        높을수록
  tight  마지막 수축 얕음                                                                       높을수록
  quiet  최근 5일 거래량 조용                                                                    높을수록
  calm   ATR% 낮음                                                                              높을수록
- 종합 점수 LEAD = resil·rsl_p·dvp·sec 평균 (주도주의 정의: 조정에 강함 + 신고가 RS선 + 큰손 + 강한 업종)
표본: 규칙 통과(rule) 와, 표본을 늘린 느슨한 조합(loose: 등급 C 제외·RS80·피벗 3%·미국은 지수 200일선 위)
"""
import sys

import numpy as np
import pandas as pd

import bt3
import bt3_data as B3

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
UP = ["resil", "ddres", "rsl_p", "dvp", "sec", "rs", "near", "tight", "quiet", "calm"]
PER = [("~2004", "1900", "2004"), ("2005~14", "2005", "2014"), ("2015~24", "2015", "2024"), ("2025~", "2025", "2100")]


def sectors(m):
    import data as D
    if m == "US":
        u = D.us_listing()
        return {k: v for k, v in zip(u["Symbol"], u["Industry"]) if isinstance(v, str) and v.strip()}
    import json
    return json.loads((bt3.OUT.parents[1] / "track" / "kr_sectors.json").read_text(encoding="utf-8"))


def feats(m, t, px):
    ic = bt3._index_close(m)
    close = pd.DataFrame({s: d["Close"] for s, d in px.items()}).astype("float32")
    dv = pd.DataFrame({s: (d["Close"] * d["Volume"]) for s, d in px.items()}).astype("float32").rolling(20, min_periods=15).mean()
    cal = close.index
    days = pd.DatetimeIndex(sorted(t["sig_date"].unique()))
    dvr = dv.reindex(days).rank(axis=1, pct=True)
    r126 = (close / close.shift(126) - 1).reindex(days).clip(-0.95, 3)
    sec = {k: v for k, v in sectors(m).items() if k in close.columns}
    g = pd.Series(sec)
    sm = pd.DataFrame({n: r126[list(ix)].mean(axis=1) for n, ix in g.groupby(g).groups.items() if len(ix) >= 5}).rank(axis=1, pct=True)
    i2 = ic.reindex(cal).ffill()
    ir = np.log(i2 / i2.shift(1)).values
    iv = i2.values
    pos = {d: k for k, d in enumerate(cal)}
    out = []
    for s, x in t.groupby("sym"):
        c = close[s].ffill(limit=5).values.astype(float)
        r = np.diff(np.log(c), prepend=np.nan)
        for idx, d in zip(x.index, x["sig_date"]):
            k = pos[d]
            a, b = r[k - 62:k + 1], ir[k - 62:k + 1]
            dn = (b < 0) & np.isfinite(a)
            w = iv[k - 125:k + 1]
            h = k - 125 + int(np.nanargmax(w))
            out.append((idx, np.nanmean((a - b)[dn]) if dn.sum() >= 10 else np.nan,
                        np.log(c[k] / c[h]) - np.log(iv[k] / iv[h]) if k - h >= 5 and c[h] > 0 else np.nan,
                        dvr.at[d, s], sm.at[d, sec[s]] if s in sec and sec[s] in sm.columns else np.nan, sec.get(s)))
    f = pd.DataFrame(out, columns=["i", "resil", "ddres", "dvp", "sec", "secname"]).set_index("i")
    t = t.join(f)
    t["near"], t["tight"], t["quiet"], t["calm"] = t["dist"].clip(upper=0), -t["last_contr"], -t["vr5"], -t["atrp"]
    # 지수가 최근 60거래일 안에 200일선 아래였는가 (지금 같은 조정 뒤 첫 신호들)
    below = (i2 < i2.rolling(200).mean()).astype(float).rolling(60, min_periods=1).max()
    t["after_corr"] = t["sig_date"].map(below).fillna(0).astype(bool)
    return t


def prep(t):
    t = t.copy()
    t["R"] = t["R_E5"].clip(-1.5, 10)            # 한두 건의 대박이 결론을 만들지 않게
    t["g"] = (t["sig_date"] - pd.Timestamp("1960-01-04")).dt.days // 14
    t = t[t.groupby("g")["sym"].transform("size") >= 2].copy()
    for f in UP:
        t["q_" + f] = t.groupby("g")[f].rank(pct=True, na_option="keep").sub(0.5 / t.groupby("g")[f].transform("count"))
    t["q_LEAD"] = t[["q_resil", "q_rsl_p", "q_dvp", "q_sec"]].mean(axis=1)
    t["q_LEAD"] = t.groupby("g")["q_LEAD"].rank(pct=True) - 0.5 / t.groupby("g")["q_LEAD"].transform("count")
    t["x"] = t["R"] - t.groupby("g")["R"].transform("mean")
    return t


def slope(t, f):
    """묶음 안 순위 1칸(꼴찌->1등)당 R 차이와 묶음 단위 t값."""
    d = t[["g", "q_" + f, "R"]].dropna()
    q = d["q_" + f] - d.groupby("g")["q_" + f].transform("mean")
    y = d["R"] - d.groupby("g")["R"].transform("mean")
    if (q ** 2).sum() < 1:
        return np.nan, np.nan, len(d)
    b = (q * y).sum() / (q ** 2).sum()
    u = (q * (y - b * q)).groupby(d["g"]).sum()
    return b, b / (np.sqrt((u ** 2).sum()) / (q ** 2).sum()), len(d)


def table(t, name):
    rows = []
    for f in UP + ["LEAD"]:
        b, tv, n = slope(t, f)
        r = {"기준": f, "전체": f"{b:+.2f}", "t": round(tv, 1), "n": n}
        sg = []
        for pn, lo, hi in PER:
            b1, t1, n1 = slope(t[(t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31")], f)
            r[pn] = f"{b1:+.2f} ({n1})" if n1 >= 40 else "-"
            if n1 >= 40:
                sg.append(np.sign(b1))
        b2, t2, n2 = slope(t[t["after_corr"]], f)
        r["조정 직후"] = f"{b2:+.2f} t{t2:+.1f} ({n2})"
        r["일관"] = "●" if len(sg) >= 3 and abs(sum(sg)) == len(sg) else ""
        rows.append(r)
    print(f"\n### {name}: 묶음 안 꼴찌→1등 R 차이 (묶음 {t['g'].nunique()}개, 거래 {len(t)}건)")
    print(pd.DataFrame(rows).to_string(index=False))


def corr_dup(t):
    """같은 묶음에서 같은 업종 두 종목 vs 다른 업종 두 종목: 결과가 함께 움직이는 정도."""
    t = t.assign(z=(t["R"] - t["R"].mean()) / t["R"].std(), loss=(t["R"] < 0).astype(float))
    s, d = [], []
    for _, x in t.dropna(subset=["secname"]).groupby("g"):
        z, l, n = x["z"].values, x["loss"].values, x["secname"].values
        for i in range(len(x)):
            for j in range(i + 1, len(x)):
                (s if n[i] == n[j] else d).append((z[i] * z[j], l[i] * l[j]))
    for nm, v in (("같은 업종", s), ("다른 업종", d)):
        v = np.array(v)
        print(f"  {nm}: 쌍 {len(v)}, R 상관 {v[:, 0].mean():+.2f}, 둘 다 손실 {v[:, 1].mean() * 100:.0f}%")


def main():
    for m in [a for a in sys.argv[1:] if a in ("US", "KR")] or ["US", "KR"]:
        px = B3.us_full() if m == "US" else B3.kr_full()
        allt, rule = bt3.v5(m)
        loose = allt[(allt["grade"] != "C") & (allt["rs"] >= 80) & (allt["dist"] >= -0.03) & ((allt["regime"] == 1) | (m == "KR"))]
        f = feats(m, loose, px)
        f["rule"] = f.index.isin(rule.index)
        f.to_pickle(bt3.OUT / f"priority_{m}.pkl")
        print(f"\n{'=' * 20} {m}  loose {len(f)} / rule {f['rule'].sum()}")
        for nm, x in (("규칙 통과", f[f["rule"]]), ("느슨한 조합", f)):
            p = prep(x)
            table(p, f"{m} {nm}")
            corr_dup(p)


if __name__ == "__main__":
    main()
