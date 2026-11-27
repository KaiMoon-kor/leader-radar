"""내러티브 신뢰도 점수 (100점).

섹터/테마 25 · 실적/가이던스 25 · 뉴스/촉매 20 · 시장 환경 15 · 개미 심리 15
- 뉴스/촉매는 Claude가 웹 검색 후 narrative_notes.json 에 기록 (미조사 시 중립 10점)
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

NOTES = Path(__file__).parent / "narrative_notes.json"
H = {"User-Agent": "Mozilla/5.0"}


def _num(s):
    try:
        return float(str(s).replace(",", "").replace("+", ""))
    except Exception:
        return np.nan


def _growth(cur, prev):
    if np.isnan(cur) or np.isnan(prev):
        return np.nan
    if prev <= 0:
        return TURN if cur > 0 else np.nan   # 흑자 전환
    return cur / prev - 1


TURN = 9.99


def _fmt(g):
    if g is None or (isinstance(g, float) and np.isnan(g)):
        return "n/a"
    return "흑자전환" if g == TURN else f"{g:+.0%}"


def _pts_growth(g, full):
    """성장률 -> 점수 (0~full)."""
    if g is None or np.isnan(g):
        return full * 0.4
    if g >= 0.5:
        return full
    if g >= 0.25:
        return full * 0.75
    if g > 0:
        return full * 0.45
    return 0.0


# ---------------- 한국 ----------------
def kr_fundamental(code):
    try:
        j = requests.get(f"https://m.stock.naver.com/api/stock/{code}/finance/quarter", headers=H, timeout=15).json()
        info = j["financeInfo"]
        keys = [t["key"] for t in info["trTitleList"]]
        cons = {t["key"] for t in info["trTitleList"] if t["isConsensus"] == "Y"}
        rows = {r["title"]: r["columns"] for r in info["rowList"]}
        get = lambda t, k: _num(rows.get(t, {}).get(k, {}).get("value"))
        actual = [k for k in keys if k not in cons]
        last = actual[-1]
        yoy_key = str(int(last[:4]) - 1) + last[4:]
        op_g = _growth(get("영업이익", last), get("영업이익", yoy_key))
        rev_g = _growth(get("매출액", last), get("매출액", yoy_key))
        fwd_g = np.nan
        if cons:
            nk = sorted(cons)[0]
            fwd_g = _growth(get("영업이익", nk), get("영업이익", str(int(nk[:4]) - 1) + nk[4:]))
        return {"quarter": last, "op_yoy": op_g, "rev_yoy": rev_g, "fwd_op_yoy": fwd_g}
    except Exception:
        return {}


def kr_flows(code):
    """최근 20일 / 5일 투자자별 순매수 수량."""
    try:
        rows = requests.get(f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=20", headers=H, timeout=15).json()
        f = lambda key, n: sum(_num(r[key]) for r in rows[:n])
        return {"frgn20": f("foreignerPureBuyQuant", 20), "inst20": f("organPureBuyQuant", 20),
                "indiv20": f("individualPureBuyQuant", 20), "frgn5": f("foreignerPureBuyQuant", 5),
                "inst5": f("organPureBuyQuant", 5), "indiv5": f("individualPureBuyQuant", 5)}
    except Exception:
        return {}


def kr_retail_score(fl):
    """개미 심리 (역발상). 기관·외국인 매수 + 개인 매도 = 건강, 개인만 매수 = 과열."""
    if not fl:
        return 7.5, "수급 데이터 없음"
    smart20 = fl["frgn20"] + fl["inst20"]
    smart5 = fl["frgn5"] + fl["inst5"]
    s = 7.5
    s += 4.5 if smart20 > 0 else -4.5
    s += 3.0 if smart5 > 0 else -3.0
    if fl["indiv20"] > 0 and smart20 < 0:
        s = min(s, 1.5)
    s = float(np.clip(s, 0, 15))
    note = f"20일 외인+기관 {smart20:+,.0f}주, 개인 {fl['indiv20']:+,.0f}주"
    return s, note


# ---------------- 미국 ----------------
def us_fundamental(sym):
    import yfinance as yf
    out = {}
    try:
        t = yf.Ticker(sym)
        q = t.quarterly_income_stmt
        if q is not None and q.shape[1] >= 5:
            def row(name):
                return q.loc[name] if name in q.index else None
            for key, name in [("op_yoy", "Operating Income"), ("rev_yoy", "Total Revenue"), ("eps_yoy", "Diluted EPS")]:
                r = row(name)
                if r is not None:
                    out[key] = _growth(float(r.iloc[0]), float(r.iloc[4]))
        try:
            tr = t.eps_trend
            if tr is not None and "0y" in tr.index:
                cur, ago = tr.loc["0y", "current"], tr.loc["0y", "30daysAgo"]
                out["eps_rev30"] = cur / ago - 1 if ago and ago > 0 else np.nan
        except Exception:
            pass
    except Exception:
        pass
    return out


def us_retail_score(sym):
    """옵션 콜/풋 거래량 비율로 개인 투기 과열 추정."""
    import yfinance as yf
    try:
        t = yf.Ticker(sym)
        calls = puts = 0
        for exp in t.options[:2]:
            ch = t.option_chain(exp)
            calls += ch.calls["volume"].fillna(0).sum()
            puts += ch.puts["volume"].fillna(0).sum()
        if puts == 0:
            return 7.5, "옵션 데이터 부족"
        r = calls / puts
        s = 3.0 if r > 3 else 8.0 if r > 1.5 else 12.0
        return s, f"콜/풋 거래량 {r:.1f}배"
    except Exception:
        return 7.5, "옵션 데이터 없음"


# ---------------- 종합 ----------------
def earnings_score(f, market):
    if not f:
        return 10.0, "실적 데이터 없음"
    g = f.get("op_yoy", np.nan)
    if market == "US" and np.isnan(g if g is not None else np.nan):
        g = f.get("eps_yoy", np.nan)
    s = _pts_growth(g, 10) + _pts_growth(f.get("rev_yoy", np.nan), 5)
    if market == "KR":
        s += _pts_growth(f.get("fwd_op_yoy", np.nan), 10)
        note = f"영업익 YoY {_fmt(g)}, 매출 YoY {_fmt(f.get('rev_yoy'))}, 다음 분기 컨센 YoY {_fmt(f.get('fwd_op_yoy'))}"
    else:
        rev = f.get("eps_rev30", np.nan)
        s += 4.0 if np.isnan(rev) else 10.0 if rev > 0.02 else 6.0 if rev >= -0.005 else 0.0
        rtxt = "n/a" if np.isnan(rev) else f"{rev:+.1%}"
        note = f"영업익 YoY {_fmt(g)}, 매출 YoY {_fmt(f.get('rev_yoy'))}, 올해 EPS 추정치 30일 변화 {rtxt}"
    return round(float(s), 1), note


def sector_score(sector_rank, sector_leaders):
    r = 0 if sector_rank is None or np.isnan(sector_rank) else sector_rank
    return round(25 * (0.7 * r / 100 + 0.3 * min(sector_leaders / 5, 1)), 1)


def load_notes():
    if NOTES.exists():
        return json.loads(NOTES.read_text(encoding="utf-8"))
    return {}


def score_all(df, regime_scores: dict):
    """df: 스크리너 후보 DataFrame. regime_scores: {'KR': x, 'US': y} (15점 만점)."""
    notes = load_notes()

    def one(row):
        m, s = row["market"], row["symbol"]
        if m == "KR":
            f = kr_fundamental(s)
            rs, rnote = kr_retail_score(kr_flows(s))
        else:
            f = us_fundamental(s)
            rs, rnote = us_retail_score(s)
        es, enote = earnings_score(f, m)
        n = notes.get(s, {})
        news = float(n.get("news", 10))
        sec = sector_score(row["sector_rank"], row["sector_leaders"])
        mkt = regime_scores[m]
        if "retail_adj" in n:
            rs = float(np.clip(rs + n["retail_adj"], 0, 15))
        total = sec + es + news + mkt + rs
        return {"symbol": s, "conf": round(total, 1), "sc_sector": sec, "sc_earn": es, "sc_news": news,
                "sc_market": mkt, "sc_retail": round(rs, 1), "earn_note": enote, "retail_note": rnote,
                "news_note": n.get("note", "미조사 (중립 10점)")}

    rows = [r for _, r in df.iterrows()]
    kr = [r for r in rows if r["market"] == "KR"]
    us = [r for r in rows if r["market"] != "KR"]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, kr))
    for r in us:              # 야후는 동시 요청 시 차단 -> 순차 + 간격
        res.append(one(r))
        time.sleep(1.0)
    return res
