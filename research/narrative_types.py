"""내러티브 논리 유형 × 주도주 규칙: 어떤 인사이트가 있나. python research/narrative_types.py

과거 큰 내러티브 에피소드(한·미)에 유형을 붙이고(사후 라벨 — 기간·업종은 역사적으로 알려진 것, 결과를 보고 고르지 않음),
그 안에서 나온 레이더 거래(현재 규칙 + 기본 셋업)를 유형별로 비교한다.
  A. 유형별 성과: 평균R(E5 = 현재 청산: 50일선을 평균 이상 거래량으로 이탈), 승률, 큰 승리(3R+) 비중, 손절 비율, 보유일
  B. 시점: 에피소드 앞 1/3·중간·뒤 1/3, 끝난 뒤 12개월 (끝 날짜는 사후 정보 -> 해석용)
  C. 청산: E1(50일선 이탈 즉시) vs E5 -> 유형마다 빠른 청산이 나은가
  D. 업종 신호(narrative_cases, 직전 월말): 초기 신호·주도 중·과열 × 유형
주의: 에피소드 안 거래가 좋게 나오는 것은 당연(사후 선택). 볼 것은 유형 사이의 차이, 시점·청산·신호의 차이.
미국 종목은 현재 상장사만 (생존 편향).
"""
import numpy as np
import pandas as pd

import bt3_data as B3
import macro_study as S
import narrative_cases as NC
import narrative_theme as NT

pd.set_option("display.width", 260)
pd.set_option("display.max_rows", 200)

# (이름, 유형, 시작, 끝, 업종들, 종목명/티커)
EP = {
    "KR": [
        ("IT·인터넷 버블", "플랫폼", "1998-10", "2000-03", ["소프트웨어와서비스", "기술하드웨어와장비", "전기통신서비스", "미디어와엔터테인먼트"], []),
        ("중국 성장: 조선·철강·기계", "수출 수요", "2003-06", "2007-10", ["자본재", "소재"], []),
        ("차화정", "수출 수요", "2009-03", "2011-07", ["자동차와부품", "에너지"], ["LG화학", "롯데케미칼", "호남석유", "금호석유", "SK이노베이션", "한화케미칼", "OCI"]),
        ("스마트폰 부품", "플랫폼", "2009-06", "2013-06", ["기술하드웨어와장비"], []),
        ("중국 소비: 화장품·면세", "수출 수요", "2014-01", "2015-07", ["내구소비재와의류", "가정용품과개인용품", "호텔,레스토랑,레저등"], []),
        ("바이오 기술수출", "기술 돌파", "2014-06", "2015-12", ["제약과생물공학"], []),
        ("바이오 2차", "기술 돌파", "2017-06", "2018-03", ["제약과생물공학"], []),
        ("메모리 슈퍼사이클", "사이클", "2016-06", "2018-05", ["반도체와반도체장비"], []),
        ("2차전지·전기차", "플랫폼", "2019-10", "2023-07", ["전자와 전기제품"],
         ["에코프로", "포스코퓨처엠", "포스코케미칼", "엘앤에프", "천보", "솔브레인", "SKC", "후성", "코스모신소재", "나노신소재"]),
        ("코로나 진단·백신", "기술 돌파", "2020-02", "2020-12", ["제약과생물공학", "건강관리장비와서비스"], []),
        ("K방산", "안보", "2022-03", "2025-12", [], ["한화에어로스페이스", "LIG넥스원", "현대로템", "한국항공우주", "한화시스템", "풍산", "SNT다이내믹스", "빅텍", "퍼스텍"]),
        ("조선 업사이클", "사이클", "2023-01", "2025-12", [], ["한국조선해양", "HD한국조선해양", "HD현대중공업", "삼성중공업", "한화오션", "대우조선해양", "HD현대미포", "현대미포조선", "HD현대마린엔진", "한화엔진"]),
        ("전력기기·원전 (AI 전력 병목)", "병목", "2023-06", "2025-12", [],
         ["HD현대일렉트릭", "현대일렉트릭", "LS ELECTRIC", "효성중공업", "일진전기", "대한전선", "두산에너빌리티", "제룡전기", "산일전기", "LS", "가온전선", "비에이치아이"]),
        ("AI 메모리 HBM", "병목", "2023-01", "2025-12", ["반도체와반도체장비"], []),
        ("밸류업·주주환원", "정책", "2024-02", "2025-12", ["은행", "보험", "증권"], ["금융지주"]),
        ("K-뷰티 수출", "수출 수요", "2024-03", "2025-12", ["내구소비재와의류", "가정용품과개인용품"], []),
    ],
    "US": [
        ("석유 위기·유가", "사이클", "1978-01", "1980-11", ["통합 오일 및 가스", "오일, 가스 탐사 및 생산", "오일 관련 서비스 및 장비", "오일 및 가스 시추"], []),
        ("레이건 국방 증강", "안보", "1980-06", "1986-12", ["항공우주 및 방위"], []),
        ("인터넷", "플랫폼", "1995-01", "2000-03", ["소프트웨어", "온라인 서비스", "IT 서비스 및 컨설팅", "통신 및 네트워킹", "컴퓨터 하드웨어"], []),
        ("저금리 주택", "정책", "2001-01", "2005-07", ["주택 건설", "건설 자재", "건설 자재 및 비품", "주택 개조 제품 및 서비스 소매"], []),
        ("중국 원자재 수요", "수출 수요", "2003-03", "2008-06",
         ["통합 오일 및 가스", "오일, 가스 탐사 및 생산", "오일 관련 서비스 및 장비", "오일 및 가스 시추", "철 및 강철", "다각적 채굴",
          "특수 채굴 및 금속", "알루미늄", "석탄", "금 제외 귀금속 및 광물", "중장비 및 차량", "해양 화물 및 물류", "농화학제"], []),
        ("스마트폰", "플랫폼", "2009-03", "2012-09", ["전화 및 소형 장치"], ["AAPL", "QCOM", "SWKS", "QRVO", "CRUS", "AVGO"]),
        ("바이오텍 붐", "기술 돌파", "2012-01", "2015-07", ["생명 공학 및 의학 연구"], []),
        ("클라우드·SaaS", "플랫폼", "2013-01", "2021-11", ["소프트웨어", "온라인 서비스"], []),
        ("반도체 사이클", "사이클", "2016-01", "2018-06", ["반도체", "반도체 장비 및 테스트"], []),
        ("감세·규제 완화 금융", "정책", "2016-11", "2018-01", ["은행", "투자 은행 및 중개 서비스"], []),
        ("전기차·클린에너지", "정책", "2019-10", "2021-02", ["재생 가능 에너지 장비 및 서비스", "재생 가능 연료", "자동차 및 트럭 제조"], []),
        ("코인", "기술 돌파", "2020-10", "2021-11", ["블록 체인 및 암호화폐"], ["COIN", "MSTR", "MARA", "RIOT"]),
        ("에너지 공급 부족", "사이클", "2021-01", "2022-11", ["통합 오일 및 가스", "오일, 가스 탐사 및 생산", "오일 관련 서비스 및 장비", "오일 및 가스 시추", "석탄"], []),
        ("우크라이나 전쟁 방산", "안보", "2022-02", "2025-12", ["항공우주 및 방위"], []),
        ("AI 칩", "병목", "2023-01", "2025-12", ["반도체", "반도체 장비 및 테스트"], ["ANET", "CLS", "COHR", "LITE", "FN", "CRDO", "ALAB", "VRT", "SMCI", "DELL"]),
        ("AI 전력", "병목", "2024-01", "2025-12", ["중전기장비", "민자 발전 사업", "우라늄"], ["GEV", "ETN", "PWR", "CEG", "VST", "TLN", "NRG", "BWXT", "OKLO", "SMR", "POWL", "HUBB"]),
        ("비만약 GLP-1", "기술 돌파", "2023-01", "2024-12", [], ["LLY", "NVO", "VKTX", "AMGN", "ALT", "SMLR"]),
    ],
}


def label(t, m):
    """거래마다 해당 에피소드(여러 개면 첫째). 열: ep, typ, pos(0~1, 에피소드 안 위치), after(끝난 뒤 12개월)."""
    gm = NC.groups(m)
    ind = t["sym"].map(gm)
    if m == "KR":
        nm = t["sym"].map(B3.kr_meta()["name"])
    else:
        nm = t["sym"]
    out = pd.DataFrame(index=t.index, columns=["ep", "typ", "pos", "after"], dtype=object)
    for name, typ, a, b, inds, names in EP[m]:
        s, e = pd.Timestamp(a), pd.Period(b, "M").end_time
        hit = ind.isin(inds)
        if names:
            hit = hit | (nm.isin(names) if m == "US" else nm.fillna("").str.contains("|".join(names)))
        inside = hit & (t["sig_date"] >= s) & (t["sig_date"] <= e) & out["ep"].isna()
        out.loc[inside, "ep"] = name
        out.loc[inside, "typ"] = typ
        out.loc[inside, "pos"] = ((t.loc[inside, "sig_date"] - s) / (e - s)).astype(float)
        aft = hit & (t["sig_date"] > e) & (t["sig_date"] <= e + pd.DateOffset(months=12)) & out["after"].isna()
        if e < pd.Timestamp("2025-12-01"):            # 아직 안 끝난 에피소드는 '끝난 뒤' 없음
            out.loc[aft, "after"] = typ
    out["pos"] = out["pos"].astype(float)
    return out


def stat(x):
    r = x["R_E5"]
    if len(r) == 0:
        return {}
    return {"건수": len(r), "평균R": round(r.mean(), 2), "중앙R": round(r.median(), 2), "승률%": round((r > 0).mean() * 100),
            "3R+%": round((r >= 3).mean() * 100), "손절%": round((r <= -0.9).mean() * 100),
            "E1 평균R": round(x["R_E1"].mean(), 2), "보유일": int(x["days_E5"].median())}


def sig_state(t, m):
    p = NC.panel(m)
    valid = p["n"] >= 5
    cum = p["cum"].drop(columns="_", errors="ignore")
    r3, r6 = (cum - cum.shift(3)).where(valid), (cum - cum.shift(6)).where(valid)
    rk3, rk6 = r3.rank(axis=1, pct=True), r6.rank(axis=1, pct=True)
    lead = rk6 >= 0.9
    a200 = p["above200"].where(valid)
    p1 = (rk3 >= 0.7) & ~lead
    hot = p["share_ratio"] > 2
    p5 = p1 & (((a200 - a200.shift(3)) >= 0.25) | (p["nh"].where(valid) >= 0.2)) & ~hot
    st = pd.DataFrame("잠잠", index=lead.index, columns=lead.columns)
    st = st.mask(p1, "막 오르는 중").mask(lead, "주도 중").mask(p5, "초기 신호").mask(hot, "과열").where(valid)
    gm = NC.groups(m)
    mo = t["sig_date"].dt.to_period("M") - 1                 # 직전 월말 신호만 사용
    ind = t["sym"].map(gm)
    out = []
    for i, k in zip(mo, ind):
        out.append(st.at[i, k] if (i in st.index and k in st.columns) else np.nan)
    return pd.Series(out, index=t.index)


def run(m):
    rule, base = NT.trades(m)
    print(f"\n{'=' * 20} {m}  (현재 규칙 {len(rule)}건, 기본 셋업 {len(base)}건)")
    for nm, t in (("현재 규칙", rule), ("기본 셋업", base)):
        t = t.copy()
        lb = label(t, m)
        t = t.join(lb)
        t["sig"] = sig_state(t, m)
        # A
        rows = [{"유형": "에피소드 밖", **stat(t[t["ep"].isna() & t["after"].isna()])}]
        for typ in ["병목", "플랫폼", "사이클", "수출 수요", "안보", "기술 돌파", "정책"]:
            x = t[t["typ"] == typ]
            if len(x):
                rows.append({"유형": typ, "에피소드": x["ep"].nunique(), **stat(x)})
        print(f"\n### {m} {nm} — A. 유형별 성과 (E5 = 현재 청산)")
        print(pd.DataFrame(rows).to_string(index=False))
        # B 시점
        rows = []
        for typ in ["병목", "플랫폼", "사이클", "수출 수요", "안보", "기술 돌파", "정책"]:
            x = t[t["typ"] == typ]
            if len(x) < 10:
                continue
            r = {"유형": typ}
            for lab, lo, hi in (("앞 1/3", 0, 1 / 3), ("중간", 1 / 3, 2 / 3), ("뒤 1/3", 2 / 3, 1.01)):
                y = x[(x["pos"] >= lo) & (x["pos"] < hi)]["R_E5"]
                r[lab] = f"{y.mean():+.2f} ({len(y)})" if len(y) >= 3 else f"- ({len(y)})"
            y = t[t["after"] == typ]["R_E5"]
            r["끝난 뒤 12개월"] = f"{y.mean():+.2f} ({len(y)})" if len(y) >= 3 else f"- ({len(y)})"
            rows.append(r)
        print(f"\n### {m} {nm} — B. 에피소드 안 시점별 평균R (건수)")
        print(pd.DataFrame(rows).to_string(index=False))
        # D 신호 × 유형
        rows = []
        for typ in ["에피소드 밖", "병목", "플랫폼", "사이클", "수출 수요", "안보", "기술 돌파", "정책", "전체"]:
            x = t[t["ep"].isna()] if typ == "에피소드 밖" else t if typ == "전체" else t[t["typ"] == typ]
            r = {"유형": typ}
            for s in ("잠잠", "막 오르는 중", "초기 신호", "주도 중", "과열"):
                y = x[x["sig"] == s]["R_E5"]
                r[s] = f"{y.mean():+.2f} ({len(y)})" if len(y) >= 5 else f"- ({len(y)})"
            rows.append(r)
        print(f"\n### {m} {nm} — D. 업종 신호(직전 월말) × 유형 평균R (건수)")
        print(pd.DataFrame(rows).to_string(index=False))
        if nm == "기본 셋업":
            rows = []
            for ep, x in t[t["ep"].notna()].groupby("ep"):
                rows.append({"에피소드": ep, "유형": x["typ"].iloc[0], **stat(x)})
            print(f"\n### {m} {nm} — 에피소드별")
            print(pd.DataFrame(rows).sort_values(["유형", "평균R"]).to_string(index=False))
            # 월 단위 t: 과열 vs 나머지 (에피소드 안)
            x = t[t["ep"].notna()]
            a, b = NT.month_cmp(x, x["sig"] == "과열", x["sig"].isin(["잠잠", "막 오르는 중", "초기 신호", "주도 중"]))
            a2, b2 = NT.month_cmp(x, x["pos"] >= 2 / 3, x["pos"] < 2 / 3)
            a3, b3 = NT.month_cmp(t, t["after"].notna(), t["ep"].isna() & t["after"].isna())
            print(f"월단위 t (에피소드 안): 과열 vs 나머지 {S.welch_t(a, b):+.1f} | 뒤 1/3 vs 앞·중간 {S.welch_t(a2, b2):+.1f} | 끝난 뒤 12개월 vs 밖 {S.welch_t(a3, b3):+.1f}")


# 사후 라벨 없이 쓸 수 있는 규칙 후보 ----------------------------------------------------------
# 구조적으로 사이클 업종 (업종 분류만으로 정함, 결과 보기 전 고정)
CYCLICAL = {
    "KR": ["반도체와반도체장비", "소재", "에너지", "운송", "디스플레이"],
    "US": ["반도체", "반도체 장비 및 테스트", "통합 오일 및 가스", "오일, 가스 탐사 및 생산", "오일 관련 서비스 및 장비", "오일 및 가스 시추",
           "오일, 가스 정제 및 마케팅", "석탄", "철 및 강철", "알루미늄", "다각적 채굴", "특수 채굴 및 금속", "상품 화학", "다각적 화학 산업",
           "해양 화물 및 물류", "중장비 및 차량", "주택 건설", "금 제외 귀금속 및 광물", "농화학제", "임업 및 목재 제품", "종이 제품"],
}


def realtime_states(m):
    """직전 월말 기준 업종 상태 + '전 주도 업종'(지난 24개월 안에 주도였다가 지금 6개월 순위 하위 절반)."""
    p = NC.panel(m)
    valid = p["n"] >= 5
    cum = p["cum"].drop(columns="_", errors="ignore")
    r6 = (cum - cum.shift(6)).where(valid)
    rk6 = r6.rank(axis=1, pct=True)
    lead = rk6 >= 0.9
    was = lead.shift(1).rolling(24, min_periods=1).max().astype(bool)
    former = was & (rk6 < 0.5) & valid
    return former


def per_t(t, mask, m, label):
    rows = []
    for pn, lo, hi in NT.PER[m]:
        sel = (t["sig_date"] >= lo) & (t["sig_date"] <= f"{hi}-12-31")
        a, b = t.loc[sel & mask, "R_E5"], t.loc[sel & ~mask, "R_E5"]
        rows.append(f"{pn} {a.mean():+.2f}/{b.mean():+.2f} ({len(a)})" if len(a) >= 5 else f"{pn} - ({len(a)})")
    a, b = NT.month_cmp(t, mask, ~mask)
    return f"{label}: " + " | ".join(rows) + f" | 월단위 t {S.welch_t(a, b):+.1f}"


def realtime(m):
    rule, base = NT.trades(m)
    former = realtime_states(m)
    gm = NC.groups(m)
    print(f"\n{'=' * 20} {m} 실시간 규칙 후보 (사후 라벨 없음). 칸 = 해당 / 나머지 평균R (해당 건수)")
    for nm, t in (("현재 규칙", rule), ("기본 셋업", base)):
        t = t.copy()
        t["sig"] = sig_state(t, m)
        ind = t["sym"].map(gm)
        mo = t["sig_date"].dt.to_period("M") - 1
        t["former"] = [bool(former.at[i, k]) if (i in former.index and k in former.columns) else False for i, k in zip(mo, ind)]
        cyc = ind.isin(CYCLICAL[m])
        print(f"\n# {nm}")
        print(per_t(t, t["former"], m, "E. 전 주도 업종(24개월 안 주도 -> 지금 하위 절반)"))
        print(per_t(t[cyc], (t["sig"][cyc]).isin(["주도 중", "과열"]), m, "F. 사이클 업종 안: 주도 중·과열 vs 나머지"))
        print(per_t(t[~cyc], (t["sig"][~cyc]).isin(["주도 중", "과열"]), m, "F'. 비사이클 업종 안: 주도 중·과열 vs 나머지"))
        print(per_t(t, cyc & t["sig"].isin(["주도 중", "과열"]), m, "G. 사이클 업종의 주도 중·과열 vs 나머지 전체"))


if __name__ == "__main__":
    import sys
    for m in [a for a in sys.argv[1:] if a in ("KR", "US")] or ["KR", "US"]:
        if "rt" in sys.argv:
            realtime(m)
        else:
            run(m)
