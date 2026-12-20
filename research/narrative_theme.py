"""테마 내러티브 검증 (사용자 정의: '숫자보다 이 자산·기업이 바꿀 미래에 대한 시장의 이야기'에 투자).
python research/narrative_theme.py [fetch]

이야기(테마)마다 (결과 보기 전에 고정)
  업종: 종목 연결. 한국 WICS 산업군, 미국 Industry (둘 다 현재 분류를 과거에 적용 — 업종은 잘 안 바뀜)
  확산 데이터
    한국: 네이버 검색어 트렌드 (NAVER API HUB, 2016~ 주간)
    미국: SEC 공시 전문 검색 — 그 이야기를 언급한 10-K·8-K 건수 (2001~ 분기) = 기업들이 이야기를 따라 쓰는 정도
    공통(전 기간): 테마 업종의 거래대금 쏠림 = 시장 전체 거래대금 중 그 업종 비중 ÷ 직전 3년 중앙값 (한국 1995~, 미국 1965~)
단계 (고정 문턱)
  관심 강도 a = log(최근 값 / 직전 1년 중앙값).   확산: 1.25배 < 관심 ≤ 2배 / 과열: 관심 > 2배 / 잠잠: 그 밖
  거래대금 쏠림 s.                                 확산: 1.25 < s ≤ 2      / 과열: s > 2        / 잠잠: 그 밖
가설
  H1 테마 안(확산 또는 과열) 레이더 거래 > 테마 밖 / 잠잠
  H2 확산 단계 매수 > 과열 단계 매수
  H3 (테마 단위) 관심은 확산인데 테마 주가가 아직 시장보다 약할 때 -> 다음 3개월 테마 수익
"""
import json
import pickle
import sys
import time
import urllib.parse

import numpy as np
import pandas as pd
import requests

import bt3_data as B3
import bt3_rules as R
import macro_study as S
from bt_data import BT

pd.set_option("display.width", 260)
pd.set_option("display.max_columns", 30)
ROOT = BT.parent.parent
UA = {"User-Agent": "trade-research/0.1 personal-research"}

THEMES = {
    "KR": {
        "반도체·AI": {"sec": ["반도체와반도체장비"], "naver": ["반도체", "HBM", "AI 반도체", "SK하이닉스", "삼성전자 주가"]},
        "2차전지·전기차": {"sec": ["전자와 전기제품", "소재"], "naver": ["2차전지", "배터리", "전기차", "에코프로", "양극재"]},
        "바이오": {"sec": ["제약과생물공학", "건강관리장비와서비스"], "naver": ["바이오주", "신약", "임상", "셀트리온", "비만치료제"]},
        "조선·방산·원전·기계": {"sec": ["자본재"], "naver": ["조선주", "방산주", "원전", "K방산", "LNG선"]},
        "자동차": {"sec": ["자동차와부품"], "naver": ["현대차 주가", "자동차주", "자율주행"]},
        "엔터·게임·콘텐츠": {"sec": ["미디어와엔터테인먼트"], "naver": ["엔터주", "K팝", "게임주", "웹툰", "하이브"]},
        "인터넷·플랫폼·SW": {"sec": ["소프트웨어와서비스"], "naver": ["플랫폼주", "카카오 주가", "네이버 주가", "메타버스", "클라우드"]},
        "디스플레이·IT기기": {"sec": ["디스플레이", "기술하드웨어와장비"], "naver": ["OLED", "디스플레이", "폴더블", "스마트폰 부품"]},
        "화학·정유·에너지": {"sec": ["에너지"], "naver": ["정유주", "유가", "화학주", "수소"]},
        "화장품·소비·여행": {"sec": ["내구소비재와의류", "호텔,레스토랑,레저등", "가정용품과개인용품"], "naver": ["화장품주", "중국 관광객", "면세점", "K뷰티"]},
    },
    "US": {
        "AI·반도체": {"sec": ["반도체", "반도체 장비 및 테스트"], "edgar": ["artificial intelligence", "machine learning", "generative AI"]},
        "인터넷·클라우드·SW": {"sec": ["소프트웨어", "온라인 서비스", "IT 서비스 및 컨설팅"], "edgar": ["cloud computing", "software-as-a-service", "e-commerce"]},
        "바이오·비만약": {"sec": ["생명 공학 및 의학 연구", "제약"], "edgar": ["gene therapy", "GLP-1", "mRNA"]},
        "셰일·원유": {"sec": ["오일, 가스 탐사 및 생산", "오일 관련 서비스 및 장비"], "edgar": ["shale", "hydraulic fracturing"]},
        "코인·블록체인": {"sec": ["블록 체인 및 암호화폐", "핀테크"], "edgar": ["blockchain", "bitcoin", "cryptocurrency"]},
        "클린에너지·전기차": {"sec": ["재생 가능 에너지 장비 및 서비스", "자동차 및 트럭 제조"], "edgar": ["electric vehicle", "solar energy", "energy transition"]},
        "주택": {"sec": ["주택 건설", "건설 자재 및 비품"], "edgar": ["housing market", "subprime"]},
        "방산·우주": {"sec": ["항공우주 및 방위"], "edgar": ["defense spending", "space launch"]},
        "전력망·데이터센터": {"sec": ["전기 부품 및 장비", "전력 유틸리티"], "edgar": ["data center", "power demand"]},
    },
}
L125, L2 = np.log(1.25), np.log(2)


def _cache(name, fn, refresh=False):
    p = BT / f"{name}.pkl"
    if p.exists() and not refresh:
        return pickle.loads(p.read_bytes())
    obj = fn()
    p.write_bytes(pickle.dumps(obj))
    return obj


# ---------- 확산 데이터 ----------
def naver_theme(refresh=False):
    import config as C

    def fn():
        h = {"X-NCP-APIGW-API-KEY-ID": C.NAVER_CLIENT_ID, "X-NCP-APIGW-API-KEY": C.NAVER_CLIENT_SECRET}
        out = {}
        for th, v in THEMES["KR"].items():
            body = {"startDate": "2016-01-01", "endDate": f"{pd.Timestamp.today() - pd.Timedelta(days=1):%Y-%m-%d}",
                    "timeUnit": "week", "keywordGroups": [{"groupName": th, "keywords": v["naver"]}]}
            r = requests.post("https://naverapihub.apigw.ntruss.com/search-trend/v1/search", json=body, headers=h, timeout=30)
            if r.status_code != 200:
                raise RuntimeError(f"네이버 {r.status_code} {r.text[:150]}")
            d = r.json()["results"][0]["data"]
            out[th] = pd.Series({pd.Timestamp(x["period"]): x["ratio"] for x in d}, dtype=float)
            time.sleep(0.3)
        return out
    return _cache("narr_theme_naver", fn, refresh)


def _edgar_count(phrase, d0, d1, forms="10-K,8-K"):
    q = urllib.parse.quote(f'"{phrase}"')
    u = (f"https://efts.sec.gov/LATEST/search-index?q={q}&forms={forms}&dateRange=custom"
         f"&startdt={d0:%Y-%m-%d}&enddt={d1:%Y-%m-%d}")
    for k in range(5):
        try:
            j = requests.get(u, headers=UA, timeout=30).json()
            if "hits" in j:
                return j["hits"]["total"]["value"]
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    return np.nan


def edgar_theme(refresh=False):
    """{테마: 분기별 언급 10-K·8-K 건수 (구절 합)} 2001Q1~."""
    from concurrent.futures import ThreadPoolExecutor
    qs = pd.period_range("2001Q1", pd.Timestamp.today().to_period("Q"), freq="Q")

    def phrase(ph):                                   # 구절마다 캐시 (중간에 끊겨도 이어 받기)
        def f():
            with ThreadPoolExecutor(4) as ex:         # SEC 허용 초당 10회 이내
                vals = list(ex.map(lambda q: _edgar_count(ph, q.start_time, q.end_time), qs))
            print("  EDGAR", ph, int(np.nansum(vals)), flush=True)
            return pd.Series(vals, index=qs, dtype=float)
        import hashlib
        return _cache(f"narr_edgar_{hashlib.md5(ph.encode()).hexdigest()[:8]}", f, refresh)

    def fn():
        out = {}
        for th, v in THEMES["US"].items():
            tot = pd.Series(0.0, index=qs)
            for ph in v["edgar"]:
                tot = tot.add(phrase(ph), fill_value=0)
            out[th] = tot
        out["_기준"] = phrase("risk factors")         # 전체 공시량 변화 보정용 흔한 구절
        return out
    return _cache("narr_theme_edgar", fn, refresh)


# ---------- 가격·거래대금 ----------
def sector_map(m):
    if m == "KR":
        sec = json.loads((ROOT / "track" / "kr_sectors.json").read_text(encoding="utf-8"))
    else:
        import data as D
        ul = D.us_listing()
        sec = dict(zip(ul["Symbol"], ul["Industry"]))
    out = {}
    for th, v in THEMES[m].items():
        for s, ind in sec.items():
            if ind in v["sec"]:
                out[s] = th
    return out


def theme_panel(m, refresh=False):
    """테마별 일별: 거래대금 비중, 동일가중 수익 지수. 유동성 하한은 bt3 방식."""
    def fn():
        from bt2 import MIN_VAL
        stocks = B3.kr_full() if m == "KR" else B3.us_full()
        mp = sector_map(m)
        close = pd.DataFrame({s: d["Close"] for s, d in stocks.items()}).astype("float32")
        vol = pd.DataFrame({s: d["Volume"] for s, d in stocks.items()}).astype("float32")
        dvd = (close * vol)
        dv = dvd.rolling(20, min_periods=15).mean()
        med = dv.median(axis=1).rolling(250, min_periods=20).mean()
        scale = (med / med.iloc[-250:].mean()).clip(upper=1.0)
        ok = dv.ge(MIN_VAL[m] * scale, axis=0)
        ret = close.pct_change(fill_method=None).where(ok.shift(1, fill_value=False)).clip(-0.5, 1.0)
        tot = dv.where(ok).sum(axis=1)
        out = {"_n": ok.sum(axis=1)}
        for th in THEMES[m]:
            cols = [s for s in close.columns if mp.get(s) == th]
            if not cols:
                continue
            out[f"{th}|share"] = dv[cols].where(ok[cols]).sum(axis=1) / tot
            out[f"{th}|ret"] = ret[cols].mean(axis=1)
            out[f"{th}|n"] = ok[cols].sum(axis=1)
        out["_mkt_ret"] = ret.mean(axis=1)
        return pd.DataFrame(out).astype("float64")
    return _cache(f"narr_theme_panel_{m}", fn, refresh)


# ---------- 단계 ----------
def stage_from(a):
    """강도(log 배수) -> 0 잠잠, 1 확산, 2 과열 (NaN 유지)."""
    s = pd.Series(np.where(a > L2, 2, np.where(a > L125, 1, 0)), index=a.index, dtype=float)
    return s.where(a.notna())


def stages(m):
    """{'관심': DataFrame(일별 단계, 테마별), '쏠림': ...} 그날 알 수 있었던 값 (하루 늦춤)."""
    P = theme_panel(m)
    cal = P.index
    out = {}
    # 거래대금 쏠림: 20일 비중 ÷ 직전 3년 중앙값
    sh = {}
    for th in THEMES[m]:
        if f"{th}|share" not in P:
            continue
        x = P[f"{th}|share"].where(P[f"{th}|n"] >= 5)
        base = x.shift(20).rolling(750, min_periods=500).median()
        sh[th] = stage_from(np.log(x / base)).shift(1)
    out["쏠림"] = pd.DataFrame(sh)
    # 관심
    att = {}
    if m == "KR":
        try:
            nv = naver_theme()
            for th, s in nv.items():
                w = s.rolling(4, min_periods=3).mean()
                b = s.shift(4).rolling(52, min_periods=40).median()
                a = np.log((w + 0.5) / (b + 0.5))
                a.index = a.index + pd.Timedelta(days=7)          # 주 시작일 표기 -> 그 주가 끝난 뒤 앎
                att[th] = stage_from(a).reindex(cal.union(a.index)).ffill().reindex(cal).shift(1)
        except Exception as e:
            print("네이버 관심 제외:", str(e)[:100])
    else:
        ed = edgar_theme()
        base_q = ed["_기준"].replace(0, np.nan)
        for th, s in ed.items():
            if th.startswith("_"):
                continue
            r = (s + 1) / base_q                                      # 전체 공시량 대비
            b = r.shift(1).rolling(4, min_periods=3).median()
            a = np.log(r / b)
            a.index = a.index.end_time.normalize() + pd.Timedelta(days=1)   # 분기 끝난 다음 날부터
            att[th] = stage_from(a).reindex(cal.union(a.index)).ffill(limit=130).reindex(cal).shift(1)
    out["관심"] = pd.DataFrame(att)
    return out, P


# ---------- 검정 ----------
PER = {"US": [("1975~94", "1975", "1994"), ("1995~09", "1995", "2009"), ("2010~26", "2010", "2026")],
       "KR": [("1996~04*", "1996", "2004"), ("2005~15", "2005", "2015"), ("2016~26", "2016", "2026")]}


def trades(m):
    t = R.load(m)
    b = t[t["base"]] if m == "US" else t[t["base"] & ~t["spac"]]
    rule = b[(b["rr_unc"] >= 3) & (b["regime"] == 1) & (b["cz"] >= 1.77)] if m == "US" else b[b["last_contr"] <= 8]
    mp = sector_map(m)
    for x in (b, rule):
        x["theme"] = x["sym"].map(mp)
    return rule, b


def month_cmp(t, mask_a, mask_b):
    d = t.assign(mo=t["sig_date"].dt.to_period("M"))
    a = d[mask_a].groupby("mo")["R_E5"].mean()
    b = d[mask_b].groupby("mo")["R_E5"].mean()
    return a, b


def h_table(t, st, m, label, src):
    """H1·H2: 신호일 그 종목 테마의 단계별 평균R. 칸 = 평균R (건수)."""
    stg = st[src]
    if stg.empty:
        return
    v = pd.Series(np.nan, index=t.index)
    for th in stg.columns:
        sel = t["theme"] == th
        if sel.any():
            v[sel] = stg[th].reindex(t.loc[sel, "sig_date"]).values
    t = t.assign(stage=v)
    groups = {"테마 밖": t["theme"].isna(), "테마·잠잠": v == 0, "테마·확산": v == 1, "테마·과열": v == 2}
    rows = []
    for nm, msk in groups.items():
        r = {"구분": nm}
        for pn, lo, hi in PER[m]:
            x = t.loc[msk & (t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31"), "R_E5"]
            r[pn] = f"{x.mean():+.2f} ({len(x)})" if len(x) >= 5 else f"- ({len(x)})"
        x = t.loc[msk, "R_E5"]
        r["전체"] = f"{x.mean():+.2f} ({len(x)})"
        rows.append(r)
    out = pd.DataFrame(rows)
    # 월 단위 t: 확산 vs 과열, 테마(확산+과열) vs 잠잠
    a, b = month_cmp(t, v == 1, v == 2)
    a2, b2 = month_cmp(t, v >= 1, v == 0)
    print(f"\n### {label} [{src}]  평균R (건수)   월단위 t: 확산−과열 {S.welch_t(a, b):+.1f}, 테마 활성−잠잠 {S.welch_t(a2, b2):+.1f}")
    print(out.to_string(index=False))
    # 테마별 (전체 기간)
    rows = []
    for th in stg.columns:
        x = t[t["theme"] == th]
        if len(x) < 20:
            continue
        r = {"테마": th, "건수": len(x)}
        for k, nm in ((0, "잠잠"), (1, "확산"), (2, "과열")):
            y = x.loc[x["stage"] == k, "R_E5"]
            r[nm] = f"{y.mean():+.2f} ({len(y)})" if len(y) >= 3 else f"- ({len(y)})"
        rows.append(r)
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))


def h3(st, P, m):
    """테마 단위: 월말마다 관심/쏠림 단계 × 테마 6개월 상대수익(시장 대비) -> 다음 3개월 테마 상대수익."""
    rows = []
    mret = P["_mkt_ret"].fillna(0)
    for src in ("관심", "쏠림"):
        stg = st[src]
        for th in stg.columns:
            if f"{th}|ret" not in P:
                continue
            rel = (np.log1p(P[f"{th}|ret"].fillna(0)) - np.log1p(mret)).clip(-0.3, 0.3)   # 데이터 오류일 하루 상한
            idx = np.exp(rel.cumsum())
            past = idx / idx.shift(126) - 1
            fut = idx.shift(-63) / idx - 1
            me = idx.groupby(idx.index.to_period("M")).tail(1).index
            d = pd.DataFrame({"s": stg[th], "past": past.shift(1), "fut": fut}).loc[me].dropna()
            d = d.iloc[::3]                                    # 3개월 겹침 없게
            for nm, msk in (("확산·주가 아직", (d["s"] == 1) & (d["past"] < 0)), ("확산·주가 이미", (d["s"] == 1) & (d["past"] >= 0)),
                            ("과열", d["s"] == 2), ("잠잠", d["s"] == 0)):
                y = d.loc[msk, "fut"]
                rows.append({"자료": src, "테마": th, "단계": nm, "n": len(y), "다음3개월 상대%": y.mean() * 100})
    t = pd.DataFrame(rows)
    agg = t.groupby(["자료", "단계"]).apply(lambda x: pd.Series({
        "테마 수": int((x["n"] > 0).sum()), "표본": int(x["n"].sum()),
        "가중 평균%": float(np.nansum(x["n"] * x["다음3개월 상대%"]) / max(x["n"].sum(), 1)),
        "플러스 테마": int((x.loc[x["n"] >= 2, "다음3개월 상대%"] > 0).sum())}), include_groups=False)
    print(f"\n### H3 {m}: 테마 다음 3개월 시장 대비 수익 (분기 표본, 테마 합산)")
    print(agg.round(2).to_string())


def main():
    if "fetch" in sys.argv:
        for m in ("KR", "US"):
            theme_panel(m)
        naver_theme()
        edgar_theme()
        return
    for m in [a for a in sys.argv[1:] if a in ("KR", "US")] or ["KR", "US"]:
        st, P = stages(m)
        rule, b = trades(m)
        print(f"\n======== {m}  테마 연결 거래: 규칙 {rule['theme'].notna().sum()}/{len(rule)}, 기본 {b['theme'].notna().sum()}/{len(b)}")
        for src in ("쏠림", "관심"):
            h_table(rule, st, m, f"{m} 현재 규칙", src)
            h_table(b, st, m, f"{m} 기본 셋업", src)
        h3(st, P, m)
        last = {src: st[src].dropna(how="all").iloc[-1] for src in st if not st[src].empty}
        print(f"\n현재 단계 ({m}, 0 잠잠 1 확산 2 과열):")
        print(pd.DataFrame(last).to_string())


if __name__ == "__main__":
    main()
