"""실러 '내러티브 경제학' 측정용 데이터. data/bt/ 캐시. python research/narrative_data.py

실러(Narrative Economics, 2019): 경제 행동을 바꾸는 것은 사람들 사이에 퍼지는 '이야기'이며, 이야기는 전염병처럼
퍼지고(감염) 잊힌다(회복). 같은 이야기가 형태를 바꿔 반복된다(영원한 내러티브). 실러는 신문·책의 단어 빈도로 쟀다.
여기서는 대중의 관심을 두 가지로 잰다:
- 위키백과 조회수 (영어: 세계·미국, 한국어: 한국 보조) 2015-07~ 일별, 사람만(agent=user)
- 네이버 데이터랩 검색어 트렌드 (한국) 2016-01~ — 키는 config_local.NAVER_CLIENT_ID / NAVER_CLIENT_SECRET

내러티브 묶음(문서·검색어)은 결과를 보기 전에 실러 책의 '영원한 내러티브' 분류를 따라 고정한다.
"""
import pickle
import sys
import time
import urllib.parse

import pandas as pd
import requests

from bt_data import BT

UA = {"User-Agent": "trade-research/0.1 (personal research script)"}
REFRESH = "--refresh" in sys.argv

# 실러의 영원한 내러티브 (책 2부) -> 측정 묶음
WIKI_EN = {
    "공황·신뢰 붕괴": ["Recession", "Financial crisis", "Stock market crash", "Bank run", "Layoff", "Great Depression"],
    "새 시대·버블": ["Economic bubble", "Dot-com bubble", "Stock market bubble", "Speculation", "Tulip mania"],
    "기계가 일자리를": ["Technological unemployment", "Automation", "Artificial general intelligence", "Workforce productivity"],
    "AI 새 시대": ["Artificial intelligence", "ChatGPT", "Large language model", "Nvidia", "OpenAI"],
    "물가·임금 악순환": ["Inflation", "Stagflation", "Hyperinflation", "Wage–price spiral"],
    "부동산 붐·붕괴": ["Real-estate bubble", "Subprime mortgage crisis", "Mortgage loan"],
    "투기 열풍(코인·밈)": ["Bitcoin", "Cryptocurrency", "Dogecoin", "Meme stock", "Robinhood Markets"],
    "금·안전자산": ["Gold as an investment", "Safe haven"],
    "관세·무역전쟁": ["Tariff", "Trade war", "China–United States trade war"],
    "전쟁·지정학": ["World War III", "Nuclear warfare"],
}
WIKI_KO = {
    "공황·신뢰 붕괴": ["경기_침체", "금융_위기", "대공황", "세계_금융_위기"],
    "물가·임금 악순환": ["인플레이션", "스태그플레이션"],
    "AI 새 시대": ["인공지능", "챗GPT"],
    "투기 열풍(코인·밈)": ["비트코인", "암호화폐"],
}
# 네이버 검색어 묶음 (한 요청에 최대 5묶음, 묶음당 최대 20단어)
NAVER = {
    "공황·신뢰 붕괴": ["경기침체", "경제위기", "금융위기", "불황", "구조조정", "폭락"],
    "새 시대·버블": ["버블", "거품", "주식 거품", "닷컴버블"],
    "주식 열풍": ["주식투자", "주식 계좌개설", "주식 시작", "동학개미", "빚투", "주식 단타"],
    "AI 새 시대": ["인공지능", "AI", "챗GPT", "엔비디아", "HBM"],
    "물가·임금 악순환": ["인플레이션", "물가상승", "스태그플레이션", "금리인상"],
    "부동산 붐·붕괴": ["부동산 폭락", "집값 폭등", "영끌", "갭투자", "전세사기"],
    "투기 열풍(코인)": ["비트코인", "코인", "가상화폐", "도지코인"],
    "환율·외환위기": ["환율", "외환위기", "IMF"],
    "2차전지": ["2차전지", "에코프로", "배터리 주식"],
    "반도체": ["반도체", "삼성전자 주가", "SK하이닉스"],
    "방산·조선·원전": ["방산주", "조선주", "원전주"],
    "바이오": ["바이오주", "신약", "임상"],
}


def _load(name, fn):
    p = BT / f"{name}.pkl"
    if p.exists() and not REFRESH:
        return pickle.loads(p.read_bytes())
    obj = fn()
    p.write_bytes(pickle.dumps(obj))
    return obj


def _wiki(project, article):
    a = urllib.parse.quote(article.replace(" ", "_"), safe="")
    u = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/{project}/all-access/user/{a}"
         f"/daily/20150701/{pd.Timestamp.today():%Y%m%d}")
    for k in range(4):
        r = requests.get(u, headers=UA, timeout=30)
        if r.status_code == 200:
            it = r.json()["items"]
            return pd.Series({pd.Timestamp(x["timestamp"][:8]): x["views"] for x in it}, dtype=float)
        if r.status_code == 404:
            return None
        time.sleep(2 + 3 * k)
    return None


def wiki():
    """{(언어, 묶음): DataFrame(문서별 일별 조회수)}"""
    def fn():
        out = {}
        for lang, groups in (("en", WIKI_EN), ("ko", WIKI_KO)):
            for g, arts in groups.items():
                cols = {}
                for a in arts:
                    s = _wiki(f"{lang}.wikipedia", a)
                    if s is None:
                        print("  없음:", lang, a, flush=True)
                        continue
                    cols[a] = s
                    time.sleep(0.2)
                out[(lang, g)] = pd.DataFrame(cols)
                print(lang, g, list(cols), flush=True)
        return out
    return _load("narr_wiki", fn)


def naver():
    """{묶음: 주간 상대 검색량 Series} 2016-01~. 묶음마다 따로 요청해서 각 묶음의 시간 비교는 일관됨."""
    import config as C

    def fn():
        # 사용자 키는 네이버 클라우드 플랫폼(NCP) API 키 (ID 10자·키 40자, 월 5만 회). 'Search Trend' 구독 필요
        h = {"X-NCP-APIGW-API-KEY-ID": C.NAVER_CLIENT_ID, "X-NCP-APIGW-API-KEY": C.NAVER_CLIENT_SECRET}
        out = {}
        for g, kws in NAVER.items():
            body = {"startDate": "2016-01-01", "endDate": f"{pd.Timestamp.today() - pd.Timedelta(days=1):%Y-%m-%d}",
                    "timeUnit": "week", "keywordGroups": [{"groupName": g, "keywords": kws}]}
            # 옛 Search Trend(naveropenapi .../datalab/v1/search)는 2026-07 종료 -> NAVER API HUB
            r = requests.post("https://naverapihub.apigw.ntruss.com/search-trend/v1/search", json=body, headers=h, timeout=30)
            if r.status_code != 200:
                raise RuntimeError(f"데이터랩 {r.status_code}: {r.text[:120]}")
            d = r.json()["results"][0]["data"]
            out[g] = pd.Series({pd.Timestamp(x["period"]): x["ratio"] for x in d}, dtype=float)
            time.sleep(0.3)
        return out
    return _load("narr_naver", fn)


def intensity(views, freq="W-FRI"):
    """묶음 강도: 문서별로 log(4주 평균 / 직전 52주 중앙값)을 구해 평균 (문서마다 규모가 달라서 각자 기준 대비).
    반환: 주간 Series. 0 = 평소, log(2)=0.69 = 평소의 2배 (전염 중)."""
    import numpy as np
    w = views.resample(freq).sum(min_count=5) if freq else views
    m4 = w.rolling(4, min_periods=3).mean()
    base = w.shift(4).rolling(52, min_periods=40).median()
    z = np.log((m4 + 1) / (base + 1))
    return z.mean(axis=1)


if __name__ == "__main__":
    w = wiki()
    for k, v in w.items():
        print(k, v.shape, v.index.min().date() if len(v) else None)
    if "naver" in sys.argv:
        n = naver()
        for k, v in n.items():
            print(k, len(v), v.idxmax().date(), v.iloc[-1])
