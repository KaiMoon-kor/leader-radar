"""한국 주도주 위험 등급 (실전 매매 모델 v1, 2026-12-24).

등급: 최근 120거래일 일간 로그수익의 표준편차를 그날 거래대금 통과 전 종목과 비교해 5등분. 1 = 가장 덜 흔들림, 5 = 가장 많이 흔들림.
근거 (research/pre_leader.py, avoid_model.py, risk_grade.py, lowrisk_leader.py. 정의·기준은 결과 전에 커밋)
  O 4·5등급 주도주는 이후 3개월에 -20% 이하로 떨어질 확률이 32~44% (1·2등급 9~18%), 2010~26년 저위험과 월 3.0%p 차이 (t 6.0)
  O 한국 주도주를 아무거나 산 사람의 연수익 중앙값: 2018~26 -9.2% -> 4·5등급을 피하면 +15.7% (코스피 12.6%)
  X 저위험 주도주가 코스피를 이긴다는 증거는 부족 (월 +0.28%p, t 0.6. 최대낙폭 -68%)
  X 미국에서는 등급 효과가 뚜렷하지 않아 쓰지 않음
  ! 전체 규칙 계좌(improve_rules.py)에서는 제외 효과가 확인되지 않음. v6.4 부터 코스피 종목에만 적용, 코스닥은 표시만
시험한 방법: 추세+RS80 이고 1~3등급인 종목, 매달 1/3 씩 사서 3개월 보유 후 교체, 동일 금액, 손절 없음.
"""
import numpy as np
import pandas as pd

MAX_GRADE = 3
WINDOW = 120


def grades(prices: dict) -> dict:
    """{종목: OHLCV} (거래대금 통과 종목 전체) -> {종목: {"grade": 1~5, "vol": 연율 변동성, "pct": 백분위}}"""
    v = {}
    for s, d in prices.items():
        c = d["Close"].astype(float)
        if len(c) >= 253:                                   # 연구와 같은 조건: RS 계산이 되는 종목
            x = np.log(c / c.shift(1)).clip(-0.4, 0.4).iloc[-WINDOW:]
            if x.notna().sum() >= 80:
                v[s] = x.std()
    p = pd.Series(v).rank(pct=True)
    return {s: {"grade": int(np.ceil(min(max(p[s] * 5, 1e-9), 5))), "vol": round(float(v[s] * np.sqrt(252)), 3), "pct": round(float(p[s]) * 100)} for s in v}


def save(g: dict, date: str):
    """화면만 배포(site_only.py)할 때 쓰도록 마지막 등급을 보관 (track/ 은 워크플로가 커밋)."""
    import json
    from pathlib import Path
    (Path(__file__).parent / "track" / "kr_risk.json").write_text(json.dumps({"date": date, "grades": g}, separators=(",", ":")), encoding="utf-8")


def saved() -> dict:
    import json
    from pathlib import Path
    p = Path(__file__).parent / "track" / "kr_risk.json"
    return json.loads(p.read_text(encoding="utf-8"))["grades"] if p.exists() else {}


def live() -> dict:
    """오늘 시세 캐시로 한국 등급. 없으면 빈 dict."""
    import datetime as dt
    import config as C
    import data as D
    if not (D.CACHE / f"kr_prices_{dt.date.today():%Y%m%d}.pkl").exists():
        return {}
    px = D.kr_prices([])
    return grades({s: d for s, d in px.items() if len(d) >= 60 and (d["Close"] * d["Volume"]).iloc[-20:].mean() >= C.KR_MIN_VALUE})
