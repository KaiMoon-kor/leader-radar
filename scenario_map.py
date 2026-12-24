"""시나리오 지도: 업종을 '움직이는 힘'이 다른 묶음으로 나눠 지금 어느 쪽이 주도하는지 보여 준다. 매수 규칙과 무관.

연구: research/scenario.py, scenario2.py, scenario3.py (2026-12-24). 확인된 것 / 안 된 것
  O 묶음이 진짜: 2011~26년 묶음 안 상관 미국 +0.28 / 밖 -0.04, 한국 +0.21 / -0.01 (무작위 묶음 1,000개보다 모두 높음)
  O 한국 묶음 6개 중 5개가 미국의 짝 묶음과 가장 닮음 -> 두 시장을 한 시나리오로 묶음
  O 판정 안정: 3·6개월 순위 평균 + 도전자가 0.10 이상 앞설 때만 월말에 교체 -> 1등 유지 중앙값 미국 3개월, 한국 2개월
  O 다음 1등은 지금 2등이 되는 경우가 미국 53%, 한국 47% (우연 14~17%). 1·2등이 역전되면 두 달 안 교체 약 70%
  X 'A 다음은 B' 식의 정해진 순서는 없음 (22%, 우연 수준)
  X 1등 시나리오가 이후 시장을 이긴다는 증거 부족 (2011~ 3개월 +1.2%p, t 1.0). 수익 예측이 아니라 지금 상태 설명
원인(CAUSE)은 두 구간 모두 부호가 맞고 뒤 구간 |t| > 2 인 것만 '확인', 2011년 이후만 맞는 것은 '최근만'.
"""
import numpy as np
import pandas as pd

REVIEWED = "2026-12-24"
MARGIN = 0.10
STRONG = 0.6
DROP = {"폐쇄형 펀드", "투자 지주 회사", "투자 관리 및 펀드 운영", "특수 REITs", "상업용 REITs", "주거용 REITs", "기타", ""}
VAR = {"mkt": "S&P500", "kospi": "코스피", "rate": "미국 10년 금리", "oil": "유가", "copper": "구리값"}

SCEN = [
    {"id": "ai", "title": "AI 인프라 확장", "force": "빅테크의 AI 투자",
     "idea": "빅테크가 AI 투자를 계속 늘리면 칩·메모리·장비·광통신·전력기기로 돈이 간다.",
     "us": ["반도체", "반도체 장비 및 테스트", "통신 및 네트워킹", "컴퓨터 하드웨어", "전자 장비 및 부품", "전기 부품 및 장비", "중전기장비", "민자 발전 사업", "우라늄"],
     "kr": ["반도체와반도체장비", "기술하드웨어와장비", "디스플레이", "전자와 전기제품"],
     "cause": ("mkt", 1, "확인"), "opp": {"US": "def", "KR": "def"}, "stories": ["memory", "power", "optical"],
     "now": "빅테크 AI 투자는 2026년 약 87% 늘고 2027년은 30% 안팎 증가로 느려진다는 예상이 많다. 줄어드는 것이 아니라 늘어나는 속도가 느려지는 단계.",
     "src": [["모닝스타", "https://www.morningstar.com/markets/ai-investment-nearly-doubled-this-year-investors-are-bracing-slowdown-2027"]],
     "on": "1~2월 빅테크 실적 발표에서 2027년 투자 계획을 올려 잡음, 메모리 가격 상승 지속",
     "off": "투자 계획 축소나 연기, 메모리 가격 하락 전환"},
    {"id": "soft", "title": "소프트웨어·보안", "force": "AI를 써서 돈 버는 기업",
     "idea": "인프라 투자 다음 차례로 AI를 쓰는 쪽(소프트웨어·보안·온라인 서비스)이 이익을 낸다.",
     "us": ["소프트웨어", "온라인 서비스", "IT 서비스 및 컨설팅", "핀테크", "기업 금융 서비스", "전문 정보 서비스"],
     "kr": ["소프트웨어와서비스", "미디어와엔터테인먼트"],
     "cause": ("rate", -1, "최근만"), "opp": {"US": "cyc", "KR": "kexp"}, "stories": ["software"],
     "now": "AI를 이용한 해킹이 늘며 한국 보안주 11곳이 올해 두 배 이상 올랐다. 다만 한국 소프트웨어 업종은 거래대금이 평소의 4배가 넘어 과열 상태다.",
     "src": [["지디넷코리아 12-21", "https://zdnet.co.kr/view/?no=20261221171443"]],
     "on": "소프트웨어 기업의 AI 매출이 실적에 찍힘, 금리 하락",
     "off": "AI가 기존 소프트웨어 가격을 깎는다는 걱정 확산, 금리 재상승"},
    {"id": "cons", "title": "소비·경기 회복", "force": "가계의 지갑",
     "idea": "경기가 버티고 소비가 살아나면 여행·외식·여가·주택으로 퍼진다.",
     "us": ["주택 건설", "레스토랑 및 바", "여가 및 오락시설", "호텔, 모텔 및 크루즈 라인", "카지노 및 도박", "의류 및 액세서리 소매", "의류 및 액세서리", "기타 전문 소매",
            "자동차 차량, 부품 및 서비스 소매", "가정용 가구", "백화점", "할인점", "항공사", "건설 자재 및 비품", "엔터테인먼트 제작"],
     "kr": [], "cause": ("mkt", 1, "확인"), "opp": {"US": "ai"}, "stories": [],
     "now": "실업률은 4.0%로 낮고 유가는 가을보다 내렸다. 반면 연준은 12월 9일 금리를 4.00~4.25%로 올렸고 10년 금리는 5% 안팎이라 주택에는 부담.",
     "src": [["CNBC 12-09", "https://www.cnbc.com/2026/12/09/fed-rate-decision-december-2026-live-updates.html"]],
     "on": "고용 유지, 유가 안정, 소비 지표 개선",
     "off": "실업률 상승, 유가 급등, 추가 금리 인상"},
    {"id": "def", "title": "방어로 피신", "force": "시장 불안",
     "idea": "시장이 흔들리면 경기와 덜 관련된 의료·식품·전력·보험으로 돈이 숨는다.",
     "us": ["전력 유틸리티", "복합 유틸리티", "천연가스 유틸리티", "수자원 유틸리티", "식품 가공", "식품 소매 및 유통", "무알콜 음료", "담배", "가정용 제품", "개인 생활 필수 용품",
            "의료 관리", "의료 시설 및 서비스", "의료 장비, 물품 및 유통", "손해보험", "복합보험 및 중개인", "재보험", "환경 서비스 및 장비"],
     "kr": ["유틸리티", "전기통신서비스", "식품,음료,담배", "소매(유통)", "식품과기본식료품소매"],
     "cause": ("mkt", -1, "확인"), "opp": {"US": "ai", "KR": "ai"}, "stories": [],
     "now": "S&P500이 200일선 근처까지 밀렸고 반도체가 크게 빠졌다. 찰스슈왑은 의료 업종을 가장 좋게 보고 2027년 이익이 22% 늘 것으로 봐서, 단순 피신이 아니라 실적 이유일 수도 있다.",
     "src": [["찰스슈왑", "https://www.schwab.com/learn/story/stock-sector-outlook"]],
     "on": "S&P500이 200일선 아래로 다시 밀림, AI 투자 걱정 확대",
     "off": "S&P500이 200일선을 확실히 회복하고 반도체가 다시 앞섬"},
    {"id": "geo", "title": "에너지·지정학 충격", "force": "전쟁과 공급망",
     "idea": "전쟁이나 운송 차질로 유가·운임이 뛰면 에너지·유조선·방산이 오른다.",
     "us": ["오일, 가스 탐사 및 생산", "통합 오일 및 가스", "오일 관련 서비스 및 장비", "오일, 가스 정제 및 마케팅", "오일 및 가스 시추", "오일 및 가스 수송 서비스", "해양 화물 및 물류", "항공우주 및 방위"],
     "kr": [], "cause": ("oil", 1, "확인"), "opp": {"US": "bio"}, "stories": ["defense"],
     "now": "호르무즈 공격이 이어지지만 유가는 고점에서 내려왔다. 유조선 운임은 10월 최고치 뒤에도 높은 수준. 2027년은 원유가 남을 것이라는 전망이 많다.",
     "src": [["지캡틴 12-22", "https://gcaptain.com/supertanker-rates-likely-to-stay-elevated-after-soaring-in-2026/"], ["골드만삭스", "https://www.goldmansachs.com/insights/articles/oil-is-estimated-to-ease-in-2027-as-suppliers-adapt-to-hormuz-disruption"]],
     "on": "호르무즈 운송이 다시 막힘, 유가 재상승",
     "off": "중동 평화 합의(운임에 가장 큰 악재), 원유 공급 과잉"},
    {"id": "fin", "title": "금리·금융", "force": "금리 수준과 주주환원",
     "idea": "금리가 오르거나 높게 유지되면 은행·보험 이익이 늘고, 한국은 주주환원 정책이 더해진다.",
     "us": ["은행", "생명 및 건강 보험", "투자 은행 및 중개 서비스", "소비자 대출"],
     "kr": ["은행", "보험", "증권", "다각화된금융"],
     "cause": ("rate", 1, "최근만"), "opp": {"US": "def", "KR": "ai"}, "stories": ["valueup"],
     "now": "연준이 9월과 12월 두 번 금리를 올렸고 2027년에도 더 올릴 수 있다고 봤다. 그런데도 미국 금융주는 약하다.",
     "src": [["CNBC 12-09", "https://www.cnbc.com/2026/12/09/fed-rate-decision-december-2026-live-updates.html"]],
     "on": "금리 추가 상승, 한국 자사주 소각·배당 확대",
     "off": "경기 침체로 대출 부실 증가, 금리 급락, 정책 후퇴"},
    {"id": "bio", "title": "바이오·신약", "force": "임상과 계약 (개별 재료)",
     "idea": "기술수출·임상 성공·비만약처럼 회사별 사건이 업종 평가를 바꾼다.",
     "us": ["생명 공학 및 의학 연구", "제약", "첨단 의료 장비 및 기술"], "kr": ["제약과생물공학", "건강관리장비와서비스"],
     "cause": None, "opp": {"US": "geo", "KR": "kexp"}, "stories": ["bio"],
     "now": "거시 변수와 뚜렷한 관계가 확인되지 않은 묶음이다. 큰 흐름보다 회사별 결과를 봐야 한다.",
     "on": "대형 기술수출, 임상 성공, 인수합병", "off": "임상 실패, 약값 인하 정책"},
    {"id": "cyc", "title": "산업·원자재 호황", "force": "세계 제조업 경기",
     "idea": "세계 제조업이 살아나면 구리·철강·화학·기계가 함께 오른다.",
     "us": ["산업용 기계 및 장비", "중장비 및 차량", "철 및 강철", "특수 채굴 및 금속", "다각적 채굴", "상품 화학", "특수 화학제", "건설 및 엔지니어링", "건설 자재", "지상 화물 및 물류", "알루미늄",
            "금", "금 제외 귀금속 및 광물"],
     "kr": [], "cause": ("copper", 1, "확인"), "opp": {"US": "soft"}, "stories": [],
     "now": "구리와 금이 9월 말보다 크게 내렸고 달러가 강하다. 원자재에는 불리한 환경.",
     "on": "구리값 상승, 달러 약세, 중국 부양책", "off": "달러 강세 지속, 제조업 둔화"},
    {"id": "kexp", "title": "한국 제조업 수출", "force": "세계 수요와 환율",
     "idea": "조선·기계·화학·자동차 수출이 늘면 한국 경기민감주가 앞선다.",
     "us": [], "kr": ["자본재", "소재", "에너지", "운송", "자동차와부품"],
     "cause": None, "opp": {"KR": "bio"}, "stories": [],
     "now": "원화가 여름보다 강해져(달러당 약 1,336원) 수출 기업에는 불리한 쪽.",
     "on": "월간 수출 증가, 조선·방산 수주", "off": "원화 강세 지속, 관세 확대"},
    {"id": "kcon", "title": "K-소비재 수출", "force": "해외 소비자",
     "idea": "화장품·식품·콘텐츠의 해외 판매가 늘면 내수주가 수출주로 다시 평가받는다.",
     "us": [], "kr": ["가정용품과개인용품", "내구소비재와의류", "호텔,레스토랑,레저등"],
     "cause": None, "opp": {"KR": "ai"}, "stories": ["kconsumer"],
     "now": "한 달 사이 점수가 크게 떨어졌다. 레이더에는 코스맥스·한국콜마가 남아 있다.",
     "on": "화장품·식품 월간 수출 증가", "off": "수출 증가율 둔화, 관세"},
]
BY = {s["id"]: s for s in SCEN}
# 1·2등 점수 차별 '두 달 안에 1등이 바뀐' 과거 비율 (scenario3.py, 1995~2026)
CHANGE = {"US": (0.68, 0.40, 0.23), "KR": (0.71, 0.54, 0.31)}


def compute(m, prices, sector):
    """prices {종목: OHLCV 2년}, sector(종목)->업종. 시나리오별 점수(월말 이력 + 오늘)와 소속 업종 상태."""
    close = pd.DataFrame({s: d["Close"] for s, d in prices.items()}).sort_index().ffill(limit=5).iloc[-520:]
    lr = np.log(close / close.shift(1)).clip(-0.4, 0.4)
    mret = lr.mean(axis=1)
    g = pd.Series({s: sector(s) for s in close.columns})
    rel, n = {}, {}
    for name, ix in g.groupby(g).groups.items():
        if isinstance(name, str) and name not in DROP and len(ix) >= 3:
            rel[name], n[name] = (lr[list(ix)].mean(axis=1) - mret).fillna(0), len(ix)
    cum = pd.DataFrame(rel).cumsum()
    r3, r6 = cum - cum.shift(63), cum - cum.shift(126)
    rk = (r3.rank(axis=1, pct=True) + r6.rank(axis=1, pct=True)) / 2
    key = m.lower()
    mem = {s["id"]: [i for i in s[key] if i in rk.columns] for s in SCEN if s[key]}
    sc = pd.DataFrame({k: rk[v].mean(axis=1) for k, v in mem.items() if v}).iloc[126:]
    me = sc.index.to_series().groupby(sc.index.to_period("M")).max()
    today = sc.index[-1]
    ends = [d for d in me if d != today or (today + pd.offsets.BDay(1)).month != today.month]
    lead, hist = None, []
    for d in ends:                                    # 월말마다: 도전자가 MARGIN 이상 앞설 때만 교체
        r = sc.loc[d]
        if lead is None or r.max() > r[lead] + MARGIN:
            lead = r.idxmax()
        hist.append({"m": d.strftime("%Y-%m"), "lead": lead})
    now, prev = sc.iloc[-1], sc.iloc[-22]
    rows = {}
    for k, v in mem.items():
        if k in sc:
            rows[k] = {"score": round(float(now[k]), 2), "chg": round(float(now[k] - prev[k]), 2),
                       "ind": sorted([{"ind": i, "rk": round(float(rk[i].iloc[-1]), 2), "r3": round(float(r3[i].iloc[-1]) * 100, 1), "n": n[i]} for i in v],
                                     key=lambda x: -x["rk"])}
            rows[k]["strong"] = sum(x["rk"] >= STRONG for x in rows[k]["ind"])
    order = sorted(rows, key=lambda k: -rows[k]["score"])
    nxt = next(k for k in order if k != lead)
    d = rows[lead]["score"] - rows[nxt]["score"]
    p = CHANGE[m][0 if d < 0 else 1 if d < 0.15 else 2]
    return {"date": str(today.date()), "lead": lead, "since": next((h["m"] for i, h in reversed(list(enumerate(hist))) if i == 0 or hist[i - 1]["lead"] != lead), None),
            "next": nxt, "gap": round(d, 2), "p_change": p, "order": order, "rows": rows, "hist": hist[-12:]}


def causes():
    """원인 변수의 최근 3개월 변화와 방향 (자기 10년 평소 3개월 변동의 0.25배 이상이면 오름/내림)."""
    import yfinance as yf
    d = yf.download(["^GSPC", "^KS11", "^TNX", "CL=F", "HG=F"], start="2016-01-01", auto_adjust=True, progress=False)["Close"]
    d = d.rename(columns={"^GSPC": "mkt", "^KS11": "kospi", "^TNX": "rate", "CL=F": "oil", "HG=F": "copper"})
    out = {}
    for v in VAR:
        s = d[v].dropna()                              # 시장마다 거래일이 달라 각자 달력으로
        x = s if v == "rate" else np.log(s.where(s > 0)).ffill()
        ch = x - x.shift(63)
        z = float(ch.iloc[-1] / ch.std())
        out[v] = {"name": VAR[v], "chg": round(float(ch.iloc[-1] if v == "rate" else np.expm1(ch.iloc[-1]) * 100), 2), "dir": 1 if z > 0.25 else -1 if z < -0.25 else 0,
                  "last": round(float(s.iloc[-1]), 2), "date": str(s.index[-1].date())}
    return out


def build(res, cs, cands):
    """res {시장: compute()}, cs causes(), cands 후보 표 -> 대시보드용. 증거 3가지: 업종 / 원인 / 반대쪽."""
    ORDER = {"매수 검토": 0, "매수 검토(거래량 확인)": 0, "돌파 대기": 1, "지수 약세 보류": 2, "참고용": 1, "위험 제외": 5, "코스닥 쉬는 기간": 5, "관찰": 3, "기대값 낮음": 4, "베이스 미완성": 5, "수축 미완성": 5, "추격 금지": 6, "손익비 부족": 7}
    out = []
    for s in SCEN:
        it = {k: s[k] for k in ("id", "title", "force", "idea", "now", "on", "off", "stories")}
        it["src"] = s.get("src", [])
        for m, r in res.items():
            if s["id"] not in r["rows"]:
                continue
            q = r["rows"][s["id"]]
            ev = [{"k": "업종", "ok": q["strong"] * 2 >= len(q["ind"]), "t": f"소속 업종 {len(q['ind'])}개 중 {q['strong']}개가 강함"}]
            if s["cause"]:
                v, sg, lv = s["cause"]
                v = "kospi" if v == "mkt" and m == "KR" else v
                c = cs[v]
                word = {1: "올랐음", -1: "내렸음", 0: "큰 변화 없음"}[c["dir"]]
                ev.append({"k": "원인", "ok": c["dir"] == sg, "t": f"{c['name']} 3개월간 {word} (" + (f"{c['chg']:+.2f}%p" if v == "rate" else f"{c['chg']:+.1f}%") + f"), {'오르면' if sg > 0 else '내리면'} 유리"
                           + (" · 2011년 이후에만 확인된 관계" if lv == "최근만" else "")})
            o = r["rows"].get(s["opp"].get(m))
            if o:
                ev.append({"k": "반대쪽", "ok": o["score"] < 0.45, "t": f"반대로 움직이던 '{BY[s['opp'][m]]['title']}'이 {'약함' if o['score'] < 0.45 else '약하지 않음'}"})
            c = cands[(cands["market"] == m) & cands["sector"].isin(s[m.lower()])]
            c = c.assign(_o=c["action"].map(ORDER).fillna(9)).sort_values(["_o", "rs"], ascending=[True, False])
            it[m] = {"score": q["score"], "chg": q["chg"], "rank": r["order"].index(s["id"]) + 1, "of": len(r["order"]), "ind": q["ind"], "strong": q["strong"], "ev": ev,
                     "n_c": int(len(c)), "stocks": [{"symbol": x["symbol"], "name": x["name"], "sector": x["sector"], "rs": x["rs"], "action": x["action"], "cand": True}
                                                    for _, x in c[c["action"] != "손익비 부족"].head(6).iterrows()]}
        out.append(it)
    cov = {}
    for m in res:
        c = cands[cands["market"] == m]
        al = {i for s in SCEN for i in s[m.lower()]}
        cov[m] = [int(c["sector"].isin(al).sum()), int(len(c))]
    return {"reviewed": REVIEWED, "scen": out, "mk": {m: {k: r[k] for k in ("date", "lead", "since", "next", "gap", "p_change", "order", "hist")} for m, r in res.items()},
            "causes": cs, "cover": cov}


def live(cands):
    """매일 실행: 오늘 시세 캐시로 계산. 없으면 None."""
    import datetime as dt
    import config as C
    import data as D
    today, res = f"{dt.date.today():%Y%m%d}", {}
    for m, fn, lst, key, mn in (("US", D.us_prices, D.us_listing, "Symbol", C.US_MIN_DOLLAR_VOL), ("KR", D.kr_prices, D.kr_listing, "Code", C.KR_MIN_VALUE)):
        if not (D.CACHE / f"{m.lower()}_prices_{today}.pkl").exists():
            continue
        ind = lst().drop_duplicates(key).set_index(key)["Industry"].to_dict()
        liq = {s: d for s, d in fn([]).items() if len(d) >= 260 and (d["Close"] * d["Volume"]).iloc[-20:].mean() >= mn}
        res[m] = compute(m, liq, lambda s: ind.get(s) if isinstance(ind.get(s), str) else "기타")
    return build(res, causes(), cands) if res else None
