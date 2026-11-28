"""적정주가 (밸류에이션 참고치).

적정주가 = 적정 PER × 선행 EPS            (일반 성장·소비·IT 등)
         = 적정 PBR × BPS(선행 있으면 선행)  (경기순환·금융, 또는 선행 EPS가 적자일 때)

적정 멀티플
- 한국: 자기 과거 3년 PER/PBR 중앙값 (네이버 연간 재무). 컨센서스가 없으면 최근 실적 EPS 사용.
- 미국: 같은 업종 대형 종목(거래대금 상위 8개)의 선행 PER/PBR 중앙값 (야후).
  미국 기업은 선행 EPS가 조정(non-GAAP) 기준이라 과거 GAAP PER과 섞지 않는다.

경기순환주는 이익 고점에서 PER이 가장 낮아 보이므로(가치 함정) PER 대신 PBR을 쓴다.
"""
import re
import time

import numpy as np
import requests

H = {"User-Agent": "Mozilla/5.0"}

# 경기순환·금융 업종 (PBR 사용). 미국 반도체는 성장주 성격이 강해 PER 유지, 한국 반도체(메모리 중심)는 PBR.
CYCLICAL_KR = r"반도체|철강|금속|화학|조선|자동차|건설|건축|기계|해운|운송|항공|에너지|정유|석유|디스플레이|은행|증권|보험|금융|종이|목재"
CYCLICAL_US = (r"Steel|Metal|Mining|Aluminum|Copper|Gold|Silver|Chemical|Oil|Gas|Energy|Coal|Auto|Marine|Shipping|"
               r"Airline|Trucking|Bank|Insurance|Capital Markets|Credit|Savings|Construction|Building|Homebuild|"
               r"Paper|Forest|Lumber|Farm|Agricultur|Machinery|Refin")
CLIP = {"PER": (5, 50), "PBR": (0.3, 10)}


def _num(s):
    try:
        return float(str(s).replace(",", "").replace("배", "").replace("원", ""))
    except Exception:
        return np.nan


def _median(xs, lo, hi):
    xs = [x for x in xs if x is not None and not np.isnan(x) and x > 0]
    if not xs:
        return np.nan
    return float(np.clip(np.median(xs), lo, hi))


def is_cyclical(market, *labels):
    pat = CYCLICAL_KR if market == "KR" else CYCLICAL_US
    return any(re.search(pat, str(l or ""), re.I) for l in labels)


def _skip(price, eps):
    """비경기 업종에서 선행 적자이거나 이익이 너무 작으면(선행 PER 100배+) 멀티플 산정이 무의미."""
    if not (eps > 0):
        return {"fv": None, "fv_note": "선행 적자 → 적정주가 산정 제외"}
    if price / eps > 100:
        return {"fv": None, "fv_note": f"선행 PER {price / eps:,.0f}배 (이익 초기) → 적정주가 산정 제외"}
    return None


def _result(price, method, mult, base, basis, mult_basis):
    if np.isnan(mult) or np.isnan(base) or base <= 0:
        return {"fv": None, "fv_note": "밸류에이션 데이터 부족"}
    fv = mult * base
    up = fv / price - 1
    label = "저평가" if up >= 0.2 else "고평가" if up <= -0.2 else "적정"
    unit = "EPS" if method == "PER" else "BPS"
    return {"fv": round(fv, 2), "fv_up": round(up, 4), "fv_label": label, "fv_method": method,
            "fv_mult": round(mult, 2), "fv_base": round(base, 2),
            "fv_note": f"{mult_basis} {method} {mult:.1f}배 × {basis} {unit} "
                       + (f"{base:,.0f}원" if basis != "선행" and basis != "현재" else f"${base:,.2f}")}


# ---------------- 한국 ----------------
def kr_value(code, sector, price):
    try:
        j = requests.get(f"https://m.stock.naver.com/api/stock/{code}/finance/annual", headers=H, timeout=15).json()
        info = j["financeInfo"]
        keys = [t["key"] for t in info["trTitleList"]]
        cons = [t["key"] for t in info["trTitleList"] if t["isConsensus"] == "Y"]
        rows = {r["title"]: r["columns"] for r in info["rowList"]}
        get = lambda t, k: _num(rows.get(t, {}).get(k, {}).get("value"))
        actual = [k for k in keys if k not in cons]
        fk = cons[0] if cons else actual[-1]
        basis = "컨센서스" if cons else "최근 실적"
        eps, bps = get("EPS", fk), get("BPS", fk)
        if np.isnan(bps):
            bps = get("BPS", actual[-1])
        per = _median([get("PER", k) for k in actual], *CLIP["PER"])
        pbr = _median([get("PBR", k) for k in actual], *CLIP["PBR"])
        cyc = is_cyclical("KR", sector)
        if not cyc:
            skip = _skip(price, eps)
            if skip:
                return skip
        if cyc or np.isnan(per):
            return _result(price, "PBR", pbr, bps, basis, "과거 3년 중앙")
        return _result(price, "PER", per, eps, basis, "과거 3년 중앙")
    except Exception:
        return {"fv": None, "fv_note": "밸류에이션 데이터 없음"}


# ---------------- 미국 ----------------
_INFO = {}


def _info(sym):
    if sym not in _INFO:
        import yfinance as yf
        try:
            i = yf.Ticker(sym).info
            _INFO[sym] = {k: i.get(k) for k in ["forwardEps", "bookValue", "forwardPE", "priceToBook", "industry", "sector"]}
        except Exception:
            _INFO[sym] = {}
        time.sleep(0.4)
    return _INFO[sym]


def us_value(sym, fdr_industry, price, peers):
    """peers: 같은 업종 종목 리스트 (거래대금 큰 순)."""
    me = _info(sym)
    if not me:
        return {"fv": None, "fv_note": "밸류에이션 데이터 없음"}
    eps, bps = _num(me.get("forwardEps")), _num(me.get("bookValue"))
    use_pbr = is_cyclical("US", fdr_industry, me.get("industry"))
    if not use_pbr:
        skip = _skip(price, eps)
        if skip:
            return skip
    key = "priceToBook" if use_pbr else "forwardPE"
    vals = [_num(_info(p).get(key)) for p in [p for p in peers if p != sym][:8]]
    lo, hi = CLIP["PBR" if use_pbr else "PER"]
    good = [v for v in vals if not np.isnan(v) and v > 0]
    if len(good) < 3:
        return {"fv": None, "fv_note": f"동종 업종 비교 종목 부족 ({len(good)}개)"}
    mult = _median(good, lo, hi)
    if use_pbr:
        return _result(price, "PBR", mult, bps, "현재", f"동종 {len(good)}개 중앙")
    return _result(price, "PER", mult, eps, "선행", f"동종 {len(good)}개 중앙")


def conf_adj(v):
    """신뢰도 보정 없음 (표시 전용).

    bt_value.py (미국 S&P500 2010~, 1,817거래): 실제 알 수 있던 TTM EPS 기준으로는 저평가/고평가 간
    성과 차이가 일관되지 않았고, 적자·PER 100배+ 종목이 오히려 가장 좋았다(평균 +0.47R).
    미래 4분기 실제 EPS(선견 편향)를 쓰면 저평가 +0.52R vs 고평가 +0.20R -> 멀티플보다 '이익이 실제로 나오는가'가 중요.
    """
    return 0.0
