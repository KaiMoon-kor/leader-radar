"""사용자 가설 (2026-12-24): '한국은 펀더멘털이 약한 코스닥이 선거·유동성 영향을 더 받는다'. python research/election_kosdaq.py

결과 전에 고정한 판정
 K1 크기: 로그수익으로, 1999·2000·2020 같은 극단 해를 빼도, 앞뒤 절반 모두에서 코스닥 홀짝 차이 > 코스피. 코스피 움직임을 통제한 뒤에도 홀수해 효과가 남는가 (t >= 2)
 K2 이유: 한국 전 종목(상폐 포함)을 약한 정도(변동성, 거래대금, 주가)로 5등분하면 홀짝 차이가 약할수록 단조롭게 커지는가. 코스닥/코스피 안에서 각각
 K3 유동성: 코스닥 거래대금이 홀수해에 늘었는가, 거래대금을 통제하면 효과가 줄어드는가
 K4 선거: 한국 선거(총선 등) 앞뒤에서 코스닥이 코스피보다 크게 움직이는가
 K5 우연: 29개 해 이름을 무작위로 섞었을 때 이만한 차이가 나올 확률. 단, 이 규칙은 같은 자료를 보고 고른 것이라 p 는 낙관적
 K6 규칙: 코스닥 11~4월 '추가 한 배'의 성과를 홀/짝, 앞/뒤 절반으로
"""
import io
import re
import zipfile
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import requests

import bt3_data as B3
import election_cycle as E


def xlsx(u):
    """openpyxl 없이 첫 시트를 표로"""
    z = zipfile.ZipFile(io.BytesIO(requests.get(u, headers=E.H, timeout=60).content))
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        ss = ["".join(t.text or "" for t in s.iter("{%s}t" % ns["m"])) for s in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns)]
    sh = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
    rows = []
    for r in ET.fromstring(z.read(sh)).iter("{%s}row" % ns["m"]):
        o = {}
        for c in r.findall("m:c", ns):
            v = c.find("m:v", ns)
            if v is not None:
                o[re.match(r"[A-Z]+", c.get("r"))[0]] = ss[int(v.text)] if c.get("t") == "s" else v.text
        rows.append(o)
    d = pd.DataFrame(rows)
    d = d[sorted(d.columns, key=lambda s: (len(s), s))]
    d.columns = d.iloc[0]
    return d.iloc[1:]


def main():
    pd.set_option("display.width", 230)
    ix = B3.indices()
    ks, kq, sp = (ix[k]["Close"].astype(float) for k in ("KOSPI", "KOSDAQ", "GSPC"))
    yl = lambda c: (np.log(c.groupby(c.index.year).last()).diff() * 100).dropna().loc[:2025]
    d = pd.DataFrame({"kq": yl(kq), "ks": yl(ks), "sp": yl(sp)}).dropna()
    d["odd"] = (d.index % 2 == 1).astype(float)
    rows = []
    for nm, q in (("전체", d), ("1999·2000 뺌", d.drop([1999, 2000])), ("1999·2000·2020 뺌", d.drop([1999, 2000, 2020])), ("앞 절반 ~2010", d.loc[:2010]), ("뒤 절반 2011~", d.loc[2011:])):
        o = {"해": f"{nm} [{len(q)}]"}
        for c, n in (("kq", "코스닥"), ("ks", "코스피")):
            a, b = q[q.odd == 1][c], q[q.odd == 0][c]
            o[f"{n} 홀/짝 평균(로그%)"] = f"{a.mean():+.0f} / {b.mean():+.0f} (t {E.tt(a, b):+.1f})"
            o[f"{n} 상승 해"] = f"{(a > 0).sum()}/{len(a)} vs {(b > 0).sum()}/{len(b)}"
        b, t, _, _ = E.ols(q["kq"], q[["odd", "ks"]])
        b2, t2, _, _ = E.ols(q["kq"], q[["odd", "ks", "sp"]])
        o["코스피 통제 후"] = f"{b['odd']:+.0f} (t {t['odd']:+.1f})"
        o["+미국 통제"] = f"{b2['odd']:+.0f} (t {t2['odd']:+.1f})"
        rows.append(o)
    print("### K1 코스닥이 코스피보다 더 영향받나")
    print(pd.DataFrame(rows).to_string(index=False))
    tr = pd.Series(E.term(d.index.values), d.index)
    print("   미국 임기 연차별 코스닥 로그%:", {int(k): f"{v.mean():+.0f} ({(v > 0).sum()}/{len(v)})" for k, v in d["kq"].groupby(tr)}, "| 코스피:", {int(k): f"{v.mean():+.0f}" for k, v in d["ks"].groupby(tr)})
    rng = np.random.default_rng(0)
    for nm, q in (("전체", d), ("1999·2000 뺌", d.drop([1999, 2000]))):
        f = lambda o: q["kq"].values[o].mean() - q["kq"].values[~o].mean()
        o = q.odd.values == 1
        sh = [f(rng.permutation(o)) for _ in range(10000)]
        print(f"### K5 {nm}: 실제 차이 {f(o):+.0f}, 무작위로 이보다 클 확률 {np.mean(np.array(sh) >= f(o)):.4f}")

    print("\n### K2 약한 종목일수록 홀짝 차이가 큰가 (한국 전 종목, 상폐 포함, 연초 기준 5등분, 동일가중 연 로그수익 %)")
    px = B3.kr_full()
    meta = B3.kr_meta()
    C = pd.DataFrame({s: v["Close"] for s, v in px.items()}).astype("float32").loc["1996":]
    V = pd.DataFrame({s: v["Volume"] for s, v in px.items()}).astype("float32").loc["1996":]
    dv = C * V
    F = C.ffill()
    vol = np.log(C / C.shift(1)).clip(-.4, .4).rolling(120, min_periods=80).std()
    adv = dv.rolling(60, min_periods=40).mean()
    last = C.index.to_series().groupby(C.index.year).max()
    mk = meta["market"].astype(str) if "market" in meta else pd.Series(dtype=str)
    print("   시장 구분:", mk.value_counts().to_dict() if len(mk) else meta.columns.tolist())
    isq = pd.Series({c: "KOSDAQ" in mk.get(c, "") or "코스닥" in mk.get(c, "") for c in C.columns})
    rec = []
    for y in range(1997, 2026):
        if y - 1 not in last.index or y not in last.index:
            continue
        a, b = last[y - 1], last[y]
        ok = C.loc[a].notna() & vol.loc[a].notna() & (adv.loc[a] > 0)
        r = np.log((F.loc[b] / C.loc[a]).clip(0.02, 10)) * 100
        for key, s in (("변동성(높을수록 약함)", vol.loc[a]), ("거래대금(작을수록 약함)", -adv.loc[a]), ("주가(낮을수록 약함)", -C.loc[a])):
            for un, m in (("전체", ok), ("코스닥", ok & isq), ("코스피", ok & ~isq)):
                if m.sum() < 60:
                    continue
                qn = np.ceil(s[m].rank(pct=True) * 5).clip(1, 5)
                for k in range(1, 6):
                    rec.append((key, un, y, k, r[m][qn == k].mean()))
    R = pd.DataFrame(rec, columns=["기준", "시장", "y", "q", "r"])
    rows = []
    for (key, un), z in R.groupby(["기준", "시장"], sort=False):
        p = z.pivot(index="y", columns="q", values="r")
        odd = p.index % 2 == 1
        o = {"기준": key, "시장": un}
        for k in range(1, 6):
            o[f"{k}{'(튼튼)' if k == 1 else '(약함)' if k == 5 else ''}"] = f"{p[k][odd].mean() - p[k][~odd].mean():+.0f}"
        s = p[5] - p[1]
        o["5-1 의 홀짝 차이 t"] = round(E.tt(s[odd], s[~odd]), 1)
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n### K3 거래대금(시장 유동성)")
    tv = pd.DataFrame({"코스닥": dv.loc[:, isq].sum(axis=1), "코스피": dv.loc[:, ~isq].sum(axis=1)})
    ty = np.log(tv.groupby(tv.index.year).mean()).diff().loc[1998:2025] * 100
    for c in ty:
        a, b = ty[c][ty.index % 2 == 1], ty[c][ty.index % 2 == 0]
        print(f"   {c} 거래대금 증가(로그%): 홀 {a.mean():+.0f} vs 짝 {b.mean():+.0f} (t {E.tt(a, b):+.1f})")
    z = d.join(ty["코스닥"].rename("tv")).dropna()
    b0, t0, _, n = E.ols(z["kq"], z[["odd"]])
    b1, t1, _, _ = E.ols(z["kq"], z[["odd", "tv"]])
    print(f"   코스닥 ~ 홀수해 {b0['odd']:+.0f} (t {t0['odd']:+.1f}) → 거래대금 통제 {b1['odd']:+.0f} (t {t1['odd']:+.1f}), 거래대금 t {t1['tv']:+.1f}  (거래대금은 주가가 올라서 느는 면도 있음)")
    db = E.load()
    km = db["kr_m2"]
    z = d.join(km.rename("m2")).dropna()
    b1, t1, _, n = E.ols(z["kq"], z[["odd", "m2"]])
    print(f"   한국 통화량 통제 {b1['odd']:+.0f} (t {t1['odd']:+.1f}), 통화량 t {t1['m2']:+.1f}, n={n}")

    print("\n### K4 한국 선거 앞뒤 (로그%, 평소 대비 초과 / 같은 방향 횟수)")
    rows = []
    for nm, ds in (("대선", E.KR_PRES), ("총선", E.KR_GEN), ("지방선거", E.KR_LOC)):
        o = {"선거": nm}
        for wn, a, b in (("전 6개월", -125, 0), ("후 6개월", 0, 125), ("후 1년", 0, 250)):
            for c, n in ((kq, "코스닥"), (ks, "코스피")):
                e = []
                for x in ds:
                    i = c.index.searchsorted(pd.Timestamp(x))
                    if i + a >= 0 and i + b < len(c) and pd.Timestamp(x) > c.index[0]:
                        e.append(np.log(c.iloc[i + b] / c.iloc[i + a]) * 100)
                m = np.log(c / c.shift(b - a)).mean() * 100
                e = np.array(e) - m
                o[f"{wn} {n}"] = f"{e.mean():+.0f} ({(e > 0).sum()}/{len(e)})"
        rows.append(o)
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n### K6 규칙: 코스닥 11~4월, 추가 한 배(지수 - 연 4%)")
    r = kq.pct_change().fillna(0)
    ex = (r - 0.04 / 252)[r.index.month.isin([11, 12, 1, 2, 3, 4])].loc["1997":]
    rows = []
    for nm, a, b in (("1997~2010", "1997", "2010"), ("2011~26", "2011", "2026"), ("2001~26 (버블 뺌)", "2001", "2026")):
        x = ex.loc[a:b]
        for on, m in (("홀수해", x.index.year % 2 == 1), ("짝수해", x.index.year % 2 == 0)):
            v = x[m]
            g = ((1 + v).groupby(v.index.year).prod() - 1) * 100
            rows.append({"기간": nm, "해": on, "연평균 %": round(g.mean(), 1), "중앙값 %": round(g.median(), 1), "플러스인 해": f"{(g > 0).sum()}/{len(g)}", "가장 나쁜 해 %": round(g.min()), "t": round(g.mean() / (g.std() / np.sqrt(len(g))), 1)})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\n### 가설 4 보충: 월수익을 연준 요인과 정책 요인으로 설명")
    cat = xlsx("https://www.policyuncertainty.com/media/Categorical_EPU_Data.xlsx")
    cat = cat[pd.to_numeric(cat.iloc[:, 0], errors="coerce").notna()]
    cat.index = pd.to_datetime(dict(year=cat.iloc[:, 0].astype(float).astype(int), month=cat.iloc[:, 1].astype(float).astype(int), day=1)) + pd.offsets.MonthEnd(0)
    nm = [str(c) for c in cat.columns]
    lg = pd.DataFrame({re.sub(r"^\s*\d+\.\s*", "", n).strip(): np.log(pd.to_numeric(cat.iloc[:, i], errors="coerce").clip(lower=1)).diff().values for i, n in enumerate(nm) if i >= 2 and n != "nan"}, index=cat.index)
    print("   범주:", list(lg.columns), str(lg.index[-1])[:7])
    ml = lambda s: s.resample("ME").last()
    ret, dy = ml(sp).pct_change() * 100, ml(ix["TNX"]["Close"].astype(float)).diff()
    fc = [c for c in lg if re.search("monetary", c, re.I)][:1]
    pc = [c for c in lg if re.search("trade|fiscal|tax", c, re.I)]
    rows = []
    for n, a, b in (("1985~2007", "1985", "2007"), ("2008~2016", "2008", "2016"), ("2017~", "2017", "2026")):
        Z = pd.concat([dy.rename("금리"), lg[fc + pc]], axis=1).loc[a:b].dropna()
        y = ret.reindex(Z.index)
        full, noF, noP = E.ols(y, Z), E.ols(y, Z[pc]), E.ols(y, Z[["금리"] + fc])
        rows.append({"기간": f"{n} [{full[3]}개월]", "전체 설명력": f"{full[2] * 100:.0f}%", "연준 몫": f"{(full[2] - noF[2]) * 100:.0f}%", "정책 몫": f"{(full[2] - noP[2]) * 100:.0f}%", "t값": full[1].round(1).to_dict()})
    pd.set_option("display.max_colwidth", 200)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
