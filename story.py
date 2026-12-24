"""내러티브 지도: 업종 선행 신호(매일) + 내러티브 가설(수동, 매달 점검) + 레이더 후보 연결.

연구: research/narrative_cases.py (업종 신호), research/narrative_map.py (구조). 2026-12-21.
업종 신호 (업종 안 유동 종목 5개 이상, 동일가중, 시장 = 전체 유동 종목 평균):
  주도 중   6개월 시장 대비 수익 상위 10%
  P1        3개월 상위 30% 이면서 아직 주도 아님
  폭 급증   200일선 위 종목 비율이 3개월 전보다 +25%p 이상
  신고가    최근 20일 안 52주 신고가 종목 비율 20% 이상
  과열      20일 거래대금 비중이 직전 1년 중앙값의 2배 초과 (매일 실행 데이터가 2년이라 1년 기준; 연구에서 1·3년 모두 같은 방향)
  P5 초기 신호 = P1 & (폭 급증 | 신고가) & 과열 아님 -> 6개월 안 주도 섹터가 될 확률 약 1.8배 (한·미 1990년대~ 세 구간 일관)
내러티브는 백테스트로 증명할 수 없는 가설이다. 종목 매수 여부는 레이더 규칙이 정한다.
"""
import numpy as np
import pandas as pd

REVIEWED = "2026-12-21"     # 내러티브 목록을 마지막으로 점검한 날 (매달 다시 본다)

# 종목 연결: us_ind/kr_ind = 업종이 거의 그 내러티브 자체인 경우만. 넓은 업종은 이름(kr_kw)·티커(us_sym)로만 연결.
STORIES = [
    {"id": "power", "title": "AI 2막: 칩에서 전력·전력망으로", "type": "병목",
     "logic": "AI 투자가 계속되며 데이터센터 전력이 모자라다 → 발전·변압기·전선·냉각이 다음 병목",
     "check": "전력기기 수주잔고, 데이터센터 전력 계약", "falsify": "AI 설비투자 축소, 전력기기 수주 둔화",
     "us_ind": ["중전기장비", "민자 발전 사업"],
     "us_sym": ["GEV", "VRT", "ETN", "PWR", "CEG", "VST", "TLN", "NRG", "BWXT", "CCJ", "OKLO", "SMR", "HUBB", "MOD", "POWL", "NVT"],
     "kr_ind": [], "kr_kw": ["HD현대일렉트릭", "LS ELECTRIC", "효성중공업", "일진전기", "대한전선", "가온전선", "제룡전기", "산일전기",
                             "두산에너빌리티", "LS에코에너지", "비에이치아이", "한전기술", "우진엔텍"]},
    {"id": "optical", "title": "AI 2막: 광통신·네트워크", "type": "병목",
     "logic": "GPU 사이 데이터 이동이 새 병목 → 광트랜시버·스위치·고속 연결 칩",
     "check": "광모듈 업체 매출 가이던스", "falsify": "빅테크 설비투자 감속",
     "us_ind": [], "us_sym": ["ANET", "CIEN", "COHR", "LITE", "FN", "CRDO", "ALAB", "AAOI", "CLS", "MRVL", "AVGO", "GLW"],
     "kr_ind": [], "kr_kw": ["대한광통신", "오이솔루션", "쏠리드", "우리로", "이수페타시스", "에이직랜드"]},
    {"id": "software", "title": "AI 3막: 쓰는 쪽 (소프트웨어·보안)", "type": "플랫폼",
     "logic": "인프라 투자 다음은 AI로 돈 버는 기업 → 소프트웨어·보안",
     "check": "소프트웨어 기업의 AI 매출·가이던스", "falsify": "AI가 소프트웨어 가격을 깎는다는 내러티브 확산",
     "us_ind": ["소프트웨어"], "us_sym": [],
     "kr_ind": [], "kr_kw": ["안랩", "지니언스", "라온시큐어", "엑스게이트", "SGA솔루션즈", "윈스", "파수", "더존비즈온", "이스트소프트",
                             "한글과컴퓨터", "삼성에스디에스", "포스코DX", "모니터랩", "드림시큐리티"]},
    {"id": "memory", "title": "메모리 슈퍼사이클 연장", "type": "사이클",
     "logic": "HBM·서버 메모리 공급 부족 지속 → 메모리·장비. 증권사 대다수가 꼽음 = 이미 대중화",
     "check": "메모리 가격, 장비 수주", "falsify": "AI 기업 자금조달 경색 → 반도체 이익 전망 하향",
     "us_ind": ["반도체 장비 및 테스트"], "us_sym": ["MU", "WDC", "STX", "SNDK"],
     "kr_ind": ["반도체와반도체장비"], "kr_kw": []},
    {"id": "kconsumer", "title": "K-화장품·식품 수출", "type": "수출 수요",
     "logic": "미국·유럽에서 K-뷰티·K-푸드 수요 → ODM·브랜드 수출 증가",
     "check": "화장품·식품 수출 통계 (관세청 월간)", "falsify": "수출 증가율 둔화, 관세",
     "us_ind": [], "us_sym": [],
     "kr_ind": [], "kr_kw": ["콜마", "코스맥스", "코스메카", "아모레", "LG생활건강", "에이피알", "실리콘투", "브이티", "클리오", "달바",
                             "펌텍", "파마리서치", "삼양식품", "농심", "오리온", "CJ제일제당", "빙그레", "한국화장품"]},
    {"id": "defense", "title": "방산·유럽 재무장", "type": "안보",
     "logic": "유럽·중동 재무장 예산 → K방산 수출, 미국 방산",
     "check": "수출 계약 공시", "falsify": "휴전, 국방예산 삭감",
     "us_ind": ["항공우주 및 방위"], "us_sym": [],
     "kr_ind": [], "kr_kw": ["한화에어로스페이스", "LIG넥스원", "현대로템", "한국항공우주", "한화시스템", "풍산", "SNT다이내믹스",
                             "빅텍", "퍼스텍", "휴니드"]},
    {"id": "bio", "title": "바이오 기술수출·비만약", "type": "기술 돌파",
     "logic": "플랫폼 기술수출·비만약 후속 → 바이오",
     "check": "기술수출 계약, 임상 결과", "falsify": "임상 실패, 약가 인하 정책",
     "us_ind": ["생명 공학 및 의학 연구", "제약"], "us_sym": [],
     "kr_ind": ["제약과생물공학"], "kr_kw": []},
    {"id": "valueup", "title": "주주환원·금융 (밸류업)", "type": "정책",
     "logic": "한국 밸류업 정책·배당 과세 개편 → 은행·보험·증권·지주",
     "check": "자사주 소각·배당 확대 공시", "falsify": "정책 후퇴",
     "us_ind": [], "us_sym": [],
     "kr_ind": ["은행", "보험", "증권"], "kr_kw": ["금융지주"]},
]


# 논리 유형: 과거 주도 섹터가 주도 섹터가 된 반복 구조 (research/narrative_cases.py 사례집)
TYPES = {
    "병목": {"desc": "큰 변화로 수요가 폭증하면, 공급이 가장 막힌 고리가 돈을 번다. 병목이 풀리면 내러티브는 다음 병목으로 옮겨 간다.",
             "past": "AI → GPU → HBM → 전력기기·원전 (2023~25), 스마트폰 → 부품 (2009~12)",
             "watch": "다음 병목이 어디인지. 공급이 늘어 병목이 풀리는 신호(증설·가격 하락)가 끝의 신호"},
    "플랫폼": {"desc": "새 기술·기기가 널리 깔리면, 그 위에서 돈을 버는 쪽(서비스·소프트웨어)으로 주도권이 넘어간다.",
              "past": "인터넷 보급 → 인터넷 기업 (1998~2000), 아이폰 → 앱·플랫폼 (2010년대), 클라우드 → SaaS",
              "watch": "실제 매출로 이어지는지. 매출 없이 기대만 오르면 과열"},
    "사이클": {"desc": "공급 부족 → 가격 상승 → 이익 급증. 증설이 끝나 공급이 넘치면 반대로 돈다.",
              "past": "메모리 슈퍼사이클 (2017, 2020~21), 조선 수주 사이클 (2005~07, 2023~)",
              "watch": "가격·재고 방향. 모두가 '이번엔 다르다'고 할 때가 꼭대기인 경우가 많음"},
    "수출 수요": {"desc": "큰 해외 시장의 수요가 새로 열리면 그 시장에 파는 업종이 주도한다.",
                "past": "중국 성장 → 조선·철강·기계 (2005~07), 중국 소비 → 화장품 (2015), 차화정 (2010~11)",
                "watch": "월간 수출 통계. 수요국의 정책·관세 변화가 반증"},
    "안보": {"desc": "전쟁·지정학 긴장이 국방·에너지·공급망 예산을 장기간 바꾼다.",
            "past": "러·우 전쟁 → K방산 (2022~), 공급망 재편 → 조선·원전 (2023~25)",
            "watch": "수주·계약 공시. 휴전·예산 삭감이 반증"},
    "기술 돌파": {"desc": "하나의 기술 성공이 업종 전체의 가치를 다시 매기게 만든다. 실패 한 번에 꺾이기도 쉽다.",
                "past": "바이오 기술수출 (2015), 비만약 GLP-1 (2023~)",
                "watch": "임상·계약 같은 확인 사건. 결과 발표 전 기대가 가장 큰 때가 위험"},
    "정책": {"desc": "정부 정책이 업종의 돈 버는 구조나 주주에게 돌려주는 몫을 바꾼다.",
            "past": "밸류업·주주환원 → 금융·지주 (2024~), 그린 뉴딜 → 2차전지·수소 (2020~21)",
            "watch": "정책이 실제 법·세제로 이어지는지. 정권·정책 후퇴가 반증"},
}


def industry_signals(prices: dict, sector) -> pd.DataFrame:
    """prices {종목: OHLCV(최소 1년+)}, sector(종목)->업종. 업종별 최신 신호 표."""
    close = pd.DataFrame({s: d["Close"] for s, d in prices.items()}).sort_index().ffill(limit=5)
    vol = pd.DataFrame({s: d["Volume"] for s, d in prices.items()}).reindex(close.index)
    close = close.iloc[-520:]
    vol = vol.iloc[-520:]
    dv = (close * vol).rolling(20, min_periods=15).mean()
    lr = np.log(close / close.shift(1)).clip(-0.4, 0.4)
    mret = lr.mean(axis=1)
    tot = dv.sum(axis=1)
    ma200 = close.rolling(200, min_periods=160).mean()
    hi = close.rolling(252, min_periods=200).max()
    nh = (close >= hi * 0.999).rolling(20, min_periods=1).max().iloc[-1].astype(bool)
    ab = (close > ma200)
    g = pd.Series({s: sector(s) for s in close.columns})
    rows = {}
    for name, cs in g.groupby(g).groups.items():
        cs = list(cs)
        if len(cs) < 5 or not isinstance(name, str) or name == "기타":
            continue
        rel = (lr[cs].mean(axis=1) - mret).fillna(0)
        share = dv[cs].sum(axis=1) / tot
        base = share.shift(20).rolling(250, min_periods=160).median()
        rows[name] = {
            "n": len(cs),
            "r3": float(rel.iloc[-63:].sum()), "r6": float(rel.iloc[-126:].sum()),
            "above200_chg": float(ab[cs].iloc[-1].mean() - ab[cs].iloc[-64].mean()) if ma200[cs].iloc[-64].notna().any() else np.nan,
            "nh": float(nh[cs].mean()),
            "share_ratio": float(share.iloc[-1] / base.iloc[-1]) if pd.notna(base.iloc[-1]) and base.iloc[-1] > 0 else np.nan,
        }
    t = pd.DataFrame(rows).T
    if t.empty:
        return t
    rk3, rk6 = t["r3"].rank(pct=True), t["r6"].rank(pct=True)
    t["lead"] = rk6 >= 0.9
    t["p1"] = (rk3 >= 0.7) & ~t["lead"]
    t["breadth"] = t["above200_chg"] >= 0.25
    t["newhigh"] = t["nh"] >= 0.2
    t["hot"] = t["share_ratio"] > 2
    t["p5"] = t["p1"] & (t["breadth"] | t["newhigh"]) & ~t["hot"]
    t["state"] = np.select([t["hot"], t["p5"], t["lead"], t["p1"]], ["과열", "초기 신호", "주도 중", "막 오르는 중"], "잠잠")
    return t


FALSIFIED = {}      # {내러티브 id: "반증 판정일"} — 2주 점검에서 반증 조건이 확인되면 여기에 넣는다 (사용자 승인 후)

# 경고 줄 (참고용, 매수 규칙은 그대로). research/narrative_types.py 2026-12-21
WARN_TYPE_HOT = {"사이클", "기술 돌파"}   # 이 유형이 과열이면 과거 새 돌파 성과 나쁨 (미국 에피소드 안 과열 월단위 t -4.3)
WARN_TYPE_ALWAYS = {"정책": "정책 내러티브는 과거 돌파 매매 성과가 약했음 (한 −0.33R, 미 −0.01R)"}


def warning(story, stage):
    if story["id"] in FALSIFIED:
        return "⛔ 내러티브 끝남 (반증 확인) — 과거 끝난 뒤 12개월 성과 나쁨"
    if story["type"] in WARN_TYPE_HOT and stage == "과열":
        return f"⚠ {story['type']} 내러티브 과열 — 과거 이 단계의 새 돌파 성과 나쁨"
    if story["type"] in WARN_TYPE_ALWAYS:
        return "⚠ " + WARN_TYPE_ALWAYS[story["type"]]
    return None


def live_signals():
    """매일 실행: 오늘 받은 시세 캐시(screen.py가 받은 것)로 업종 신호. 없으면 빈 dict."""
    import datetime as dt
    import config as C
    import data as D
    today = f"{dt.date.today():%Y%m%d}"
    out = {}
    for m, fn, lst, key, mn in (("KR", D.kr_prices, D.kr_listing, "Code", C.KR_MIN_VALUE),
                                ("US", D.us_prices, D.us_listing, "Symbol", C.US_MIN_DOLLAR_VOL)):
        if not (D.CACHE / f"{m.lower()}_prices_{today}.pkl").exists():
            continue
        try:
            px = fn([])
            ind = lst().set_index(key)["Industry"].to_dict()
            liq = {s: d for s, d in px.items() if len(d) >= 260 and (d["Close"] * d["Volume"]).iloc[-20:].mean() >= mn}
            out[m] = industry_signals(liq, lambda s: ind.get(s) if isinstance(ind.get(s), str) and ind[s].strip() else "기타")
        except Exception as e:
            print("업종 신호 실패", m, repr(e)[:150])
    return out


MEMBERS_MAX = 8      # 내러티브·시장마다 보여줄 종목 수


def live_members():
    """매일 실행: 오늘 시세 캐시로 내러티브별 소속 종목 전체(레이더 후보가 아니어도) + 차트.
    반환 ({story_id: {market: [행]}}, {"시장:종목": 차트}). 캐시 없으면 ({}, {})."""
    import datetime as dt
    import json
    import analysis as A
    import config as C
    import data as D
    from report import chart_series
    today = f"{dt.date.today():%Y%m%d}"
    mem, charts = {}, {}
    for m, fn, lst, key, mn in (("KR", D.kr_prices, D.kr_listing, "Code", C.KR_MIN_VALUE),
                                ("US", D.us_prices, D.us_listing, "Symbol", C.US_MIN_DOLLAR_VOL)):
        if not (D.CACHE / f"{m.lower()}_prices_{today}.pkl").exists():
            continue
        try:
            px = fn([])
            li = lst().drop_duplicates(key).set_index(key)
            liq = {s: d for s, d in px.items() if len(d) >= 60 and (d["Close"] * d["Volume"]).iloc[-20:].mean() >= mn}
            rs = pd.Series({s: A.rs_raw(d["Close"]) for s, d in liq.items()}).dropna().rank(pct=True) * 100
            for s in STORIES:
                ind, sym = s[f"{m.lower()}_ind"], (s.get("us_sym", []) if m == "US" else [])
                kw = s.get("kr_kw", []) if m == "KR" else []
                rows = []
                for code, d in liq.items():
                    if code not in li.index:
                        continue
                    name, sec = str(li.at[code, "Name"]), li.at[code, "Industry"]
                    if not (sec in ind or code in sym or any(k in name for k in kw)):
                        continue
                    c = d["Close"]
                    rows.append({"symbol": code, "name": name, "sector": sec if isinstance(sec, str) else "",
                                 "rs": round(float(rs.get(code, np.nan)), 0) if code in rs.index else None,
                                 "r3": round(float(c.iloc[-1] / c.iloc[-64] - 1) * 100, 1) if len(c) > 64 else None,
                                 "hi52": round(float(c.iloc[-1] / c.iloc[-252:].max() - 1) * 100, 1),
                                 "up50": bool(c.iloc[-1] > c.iloc[-50:].mean())})
                rows.sort(key=lambda r: -(r["rs"] or 0))
                mem.setdefault(s["id"], {})[m] = rows
                for r in rows[:MEMBERS_MAX * 2]:   # 후보가 앞자리를 차지해도 남는 자리를 채울 만큼
                    ch = chart_series(liq[r["symbol"]], 120)
                    ch["v"] = [int(v) for v in ch["v"]]
                    try:   # 후보와 같은 식으로 베이스·피벗·손절 (analysis.analyze_base / risk_reward). 참고용
                        dd = liq[r["symbol"]]
                        b = A.analyze_base(dd)
                        if b is not None:
                            rr = A.risk_reward(b, None, float(dd["High"].max()), cap=C.RR_TARGET_CAP[m])
                            ch["lv"] = {"pivot": round(b["pivot"], 2), "plan_entry": round(rr["entry"], 2), "stop": round(rr["stop"], 2),
                                        "stop_pct": round(rr["stop_pct"], 4), "state": b["state"],
                                        "contractions": b["contractions"], "base_pts": json.loads(b["base_pts"])}
                    except Exception:
                        pass
                    charts[f"{m}:{r['symbol']}"] = ch
        except Exception as e:
            print("내러티브 종목 실패", m, repr(e)[:150])
    return mem, charts


def tag_candidates(cands: pd.DataFrame, stories_out: list) -> dict:
    """{(market, symbol): [{id, title, type, stage, warn}]} — 레이더 후보 배지용."""
    tags = {}
    for s, it in zip(STORIES, stories_out):
        for m in ("US", "KR"):
            for _, r in _members(s, cands, m).iterrows():
                tags.setdefault(f"{m}:{r['symbol']}", []).append(
                    {"id": s["id"], "title": s["title"], "type": s["type"], "stage": it[m]["stage"], "warn": it[m]["warn"]})
    return tags


ACTION_ORDER = {"매수 검토": 0, "매수 검토(거래량 확인)": 0, "돌파 대기": 1, "관찰": 2, "베이스 미완성": 3, "수축 미완성": 3,
                "지수 약세 보류": 4, "참고용": 1, "위험 제외": 5, "코스닥 쉬는 기간": 5, "추격 금지": 5, "기대값 낮음": 6, "손익비 부족": 7}


def _members(s, cands, m):
    c = cands[cands["market"] == m]
    ind, sym, kw = s[f"{m.lower()}_ind"], s.get("us_sym", []) if m == "US" else [], s.get("kr_kw", []) if m == "KR" else []
    sel = c["sector"].isin(ind) | c["symbol"].isin(sym)
    if kw:
        sel = sel | c["name"].fillna("").str.contains("|".join(map(lambda x: x.replace("(", r"\("), kw)))
    return c[sel]


def _stage(states):
    return ("과열 주의" if "과열" in states else "초기 신호" if "초기 신호" in states
            else "주도 중" if "주도 중" in states else "막 오르는 중" if "막 오르는 중" in states else "잠잠")


def strong_unmapped(cands: pd.DataFrame, sig: dict, tags: dict) -> dict:
    """내러티브가 없는데 레이더 종목(추세 + RS 80 통과)이 몰린 업종: {시장: [{ind, k, n, pct, r3, state, stocks}]}.
    시장 전체 통과 비율의 2배 이상이고 3종목 이상. 새 내러티브를 찾을 곳을 알려 주는 용도 (수익 예측 아님, narrative_overlap.py)."""
    out = {}
    for m, t in sig.items():
        c = cands[(cands["market"] == m) & (cands["sector"] != "기타")]
        if not len(t) or not len(c):
            out[m] = []
            continue
        base = len(c) / t["n"].sum()
        c = c[[f"{m}:{s}" not in tags for s in c["symbol"]]]
        rows = []
        for ind, x in c.groupby("sector"):
            if ind not in t.index:
                continue
            k, n = len(x), max(int(t.loc[ind, "n"]), len(x))
            if k < 3 or k / n < 2 * base:
                continue
            x = x.assign(_o=x["action"].map(ACTION_ORDER).fillna(9)).sort_values(["_o", "rs"], ascending=[True, False])
            rows.append({"ind": ind, "k": k, "n": n, "pct": round(k / n * 100), "r3": round(float(t.loc[ind, "r3"]) * 100, 1),
                         "state": t.loc[ind, "state"],
                         "stocks": [{"symbol": r["symbol"], "name": r["name"], "sector": ind, "rs": r["rs"], "action": r["action"], "cand": True}
                                    for _, r in x.head(5).iterrows()]})
        out[m] = sorted(rows, key=lambda r: -r["pct"])[:8]
    return out


def build(cands: pd.DataFrame, sig: dict, members: dict | None = None) -> dict:
    """cands: 레이더 후보 표, sig: {'US': industry_signals, 'KR': ...} -> 대시보드용 dict."""
    out = []
    for s in STORIES:
        item = {k: s[k] for k in ("id", "title", "type", "logic", "check", "falsify")}
        for m in ("US", "KR"):
            ind, has = s[f"{m.lower()}_ind"], bool(s[f"{m.lower()}_ind"] or (s.get("us_sym") if m == "US" else s.get("kr_kw")))
            if not has:
                continue
            t = sig.get(m, pd.DataFrame())
            chips = [{"ind": i, "state": (t.loc[i, "state"] if i in t.index else "자료 없음"),
                      "r3": (round(float(t.loc[i, "r3"]) * 100, 1) if i in t.index else None)} for i in ind]
            x = _members(s, cands, m).copy()
            # 연결된 종목의 업종 신호도 (업종 지정 없이 종목으로만 연결된 내러티브)
            if not ind and len(x) and len(t):
                for i in x["sector"].dropna().unique():
                    if i in t.index:
                        chips.append({"ind": i, "state": t.loc[i, "state"], "r3": round(float(t.loc[i, "r3"]) * 100, 1), "via": True})
            x["_o"] = x["action"].map(ACTION_ORDER).fillna(9)
            x = x.sort_values(["_o", "rs"], ascending=[True, False])
            stocks = [{"symbol": r["symbol"], "name": r["name"], "sector": r["sector"], "rs": r["rs"],
                       "rr": (None if pd.isna(r.get("rr")) else round(float(r["rr"]), 1)), "action": r["action"], "cand": True}
                      for _, r in x.iterrows()]
            # 레이더 후보가 아닌 소속 종목도 매일 (RS 순). 후보 먼저, 합쳐서 MEMBERS_MAX개
            mm = (members or {}).get(s["id"], {}).get(m, [])
            seen = {r["symbol"] for r in stocks}
            extra = [dict(r, action="후보 아님", cand=False) for r in mm if r["symbol"] not in seen]
            info = {r["symbol"]: r for r in mm}
            for r in stocks:
                r.update({k: info[r["symbol"]][k] for k in ("r3", "hi52", "up50") if r["symbol"] in info})
            item[m] = {"chips": chips, "n": int(len(x)), "n_all": len(seen | {r["symbol"] for r in mm}),
                       "stocks": (stocks + extra)[:max(MEMBERS_MAX, min(len(stocks), 12))]}
            ms = [c["state"] for c in chips]
            item[m]["stage"] = _stage(ms)
            item[m]["warn"] = warning(s, "과열" if "과열" in ms else item[m]["stage"])
        states = [c["state"] for mm in ("US", "KR") if mm in item for c in item[mm]["chips"]]
        item["stage"] = _stage(states)
        st_raw = "과열" if "과열" in states else item["stage"]
        item["warn"] = warning(s, st_raw)
        item["falsified"] = FALSIFIED.get(s["id"])
        out.append(item)
    first = {}
    for m, t in sig.items():
        if len(t):
            mapped = {i for s in STORIES for i in s[f"{m.lower()}_ind"]}
            f = t[t["p5"] & ~t.index.isin(mapped)].sort_values("r3", ascending=False).head(8)
            first[m] = [{"ind": i, "r3": round(float(f.loc[i, "r3"]) * 100, 1), "n": int(f.loc[i, "n"])} for i in f.index]
    tags = tag_candidates(cands, out)
    return {"reviewed": REVIEWED, "types": TYPES, "stories": out, "data_first": first,
            "strong": strong_unmapped(cands, sig, tags), "tags": tags, "has_signals": sorted(sig.keys())}
