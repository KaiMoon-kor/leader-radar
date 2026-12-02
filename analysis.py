"""차트 분석: 추세 조건, 상대강도, 베이스/VCP, 돌파 상태, 손익비."""
import json

import numpy as np
import pandas as pd

import config as C


def rs_raw(close: pd.Series) -> float:
    """IBD식 상대강도 원점수: 최근 3개월에 가중치 2배."""
    if len(close) < 253:
        return np.nan
    c = close.iloc[-1]
    r = lambda n: c / close.iloc[-1 - n] - 1
    return 0.4 * r(63) + 0.2 * r(126) + 0.2 * r(189) + 0.2 * r(252)


def trend_template(df: pd.DataFrame) -> dict:
    c = df["Close"]
    if len(c) < 253:
        return {"ok": False}
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    hi52, lo52 = df["High"].iloc[-252:].max(), df["Low"].iloc[-252:].min()
    last = c.iloc[-1]
    checks = {
        "종가>150·200일선": last > s150.iloc[-1] and last > s200.iloc[-1],
        "150일선>200일선": s150.iloc[-1] > s200.iloc[-1],
        "200일선 상승": s200.iloc[-1] > s200.iloc[-22],
        "50일선>150·200일선": s50.iloc[-1] > s150.iloc[-1] and s50.iloc[-1] > s200.iloc[-1],
        "종가>50일선": last > s50.iloc[-1],
        "52주 저가 대비 +30%": last >= lo52 * (1 + C.MIN_FROM_LOW),
        "52주 고가 대비 -25% 이내": last >= hi52 * (1 - C.MAX_FROM_HIGH),
    }
    return {"ok": all(checks.values()), "checks": checks, "hi52": hi52,
            "pct_from_high": last / hi52 - 1, "sma50": s50.iloc[-1]}


def atr_pct(df, n=20):
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.rolling(n).mean().iloc[-1] / c.iloc[-1])


def zigzag(high: np.ndarray, low: np.ndarray, thr: float):
    """고점/저점 지그재그. 확정 피벗 리스트 [(idx, price, 'H'|'L')] 와 진행 중 극점 반환."""
    piv = []
    direction = 0  # 1 상승 중(고점 추적), -1 하락 중(저점 추적)
    ext_i, ext_p = 0, high[0]
    lo_i, lo_p = 0, low[0]
    for i in range(1, len(high)):
        if direction >= 0:
            if high[i] > ext_p:
                ext_i, ext_p = i, high[i]
            if low[i] < ext_p * (1 - thr):
                piv.append((ext_i, ext_p, "H"))
                direction, ext_i, ext_p = -1, i, low[i]
                continue
        if direction == -1:
            if low[i] < ext_p:
                ext_i, ext_p = i, low[i]
            if high[i] > ext_p * (1 + thr):
                piv.append((ext_i, ext_p, "L"))
                direction, ext_i, ext_p = 1, i, high[i]
    tentative = (ext_i, ext_p, "H" if direction >= 0 else "L")
    return piv, tentative


def analyze_base(df: pd.DataFrame, lookback=130) -> dict | None:
    """가장 최근 베이스를 찾아 수축(contraction), 피벗, 손절 후보, 상태를 계산."""
    d = df.iloc[-lookback:]
    b = analyze_base_arr(d["High"].values, d["Low"].values, d["Close"].values,
                         d["Volume"].values, atr_pct(df))
    if b is not None:   # 차트 표시용: 베이스 고점부터의 지그재그 꼭짓점 [날짜(mm-dd), 가격, H/L]
        b["base_pts"] = json.dumps([[d.index[i].strftime("%m-%d"), round(float(p), 2), t] for i, p, t in b.pop("_pts")])
    return b


def analyze_base_arr(h, l, c, v, atrp) -> dict | None:
    """analyze_base 핵심 (numpy 배열). 백테스트와 실전이 같은 코드를 씀."""
    n = len(h)
    thr = max(0.04, 1.5 * atrp)
    piv, tent = zigzag(h, l, thr)
    highs = [p for p in piv if p[2] == "H"]
    if not highs:
        return None
    # 베이스 고점 = 확정된 고점 중 최고가 (최소 10일 전)
    cand = [p for p in highs if p[0] <= n - 10]
    if not cand:
        return None
    base_hi = max(cand, key=lambda p: p[1])
    seq = [p for p in piv if p[0] >= base_hi[0]]
    # 수축 깊이: H -> 다음 L
    contractions = []
    for a, b in zip(seq, seq[1:]):
        if a[2] == "H" and b[2] == "L":
            contractions.append((a[1] - b[1]) / a[1])
    last_conf = seq[-1]
    # 현재 진행 중인 구간
    if last_conf[2] == "H":          # 고점 확정 후 하락/횡보 중 (tentative=저점)
        pivot = last_conf[1]
        stop_low = tent[1]
        contractions.append((pivot - stop_low) / pivot)
        broke_idx = None
    else:                            # 저점 확정 후 반등 중 (tentative=고점)
        prev_h = [p for p in seq if p[2] == "H"][-1]
        pivot = prev_h[1]
        stop_low = last_conf[1]
        above = np.where(c[last_conf[0]:] > pivot)[0]
        broke_idx = last_conf[0] + above[0] if len(above) else None
    if not contractions:
        return None
    base_lo = l[base_hi[0]:].min()
    base_len = n - base_hi[0]
    depth = (base_hi[1] - base_lo) / base_hi[1]
    tightening = all(b <= a * 1.15 for a, b in zip(contractions, contractions[1:]))
    vol50 = v[-50:].mean()
    pre = v[-10:] if broke_idx is None else v[max(0, broke_idx - 10):broke_idx]
    dry_up = pre.mean() / vol50 if vol50 > 0 else np.nan
    # 거래량 필터(bt_vol.py 최적화): 최근(돌파했으면 돌파 직전) 5일 평균 ÷ 50일 평균 < 1.0
    pre5 = v[-5:] if broke_idx is None else v[max(0, broke_idx - 5):broke_idx]
    vol50b = vol50 if broke_idx is None else v[max(0, broke_idx - 50):broke_idx].mean()
    vol5 = pre5.mean() / vol50b if len(pre5) and vol50b > 0 else np.nan
    is_vcp = (2 <= len(contractions) <= 6 and tightening and contractions[-1] <= 0.12
              and contractions[0] <= 0.40 and base_len >= 15)
    # 상태
    last = c[-1]
    days_since = None
    breakout_vol = None
    if broke_idx is not None:
        days_since = n - 1 - broke_idx
        breakout_vol = v[broke_idx] / v[max(0, broke_idx - 50):broke_idx].mean()
    if last > pivot * (1 + C.EXTENDED):
        state = "연장"
    elif last > pivot:
        state = "돌파" if (breakout_vol or 0) >= C.BREAKOUT_VOL_MULT else "돌파(거래량 약함)"
    elif last >= pivot * (1 - C.NEAR_PIVOT):
        state = "피벗 근접"
    else:
        state = "형성 중"
    return {
        "pivot": float(pivot), "base_high": float(base_hi[1]), "base_low": float(base_lo),
        "base_depth": float(depth), "base_len": int(base_len),
        "contractions": [round(float(x) * 100, 1) for x in contractions],
        "tightening": bool(tightening), "is_vcp": bool(is_vcp), "dry_up": float(dry_up), "vol5": float(vol5),
        # 기대값 지표: 마지막 수축 깊이를 평소 변동성(ATR%) 단위로 (bt_ev.py). 백테스트는 반올림한 % 값 ÷ ATR%
        "cz": float(round(contractions[-1] * 100, 1) / (atrp * 100)) if atrp > 0 else float("nan"),
        "stop_low": float(stop_low), "state": state, "days_since_breakout": days_since,
        "breakout_vol": None if breakout_vol is None else float(breakout_vol),
        "_pts": seq + ([tent] if tent[0] > seq[-1][0] else []),
    }


def grade(base: dict) -> str:
    """셋업 품질. A=VCP 완성, B=마지막 수축 15% 이하 & 베이스 깊이 35% 이하, C=베이스 미완성."""
    if base["is_vcp"]:
        return "A"
    if base["contractions"][-1] <= 15 and base["base_depth"] <= 0.35:
        return "B"
    return "C"


def risk_reward(base: dict, hi52: float, hist_high: float, cap: bool = True) -> dict:
    """진입/손절/목표/손익비. cap=False 면 1차 목표를 2년 고점에서 자르지 않는다 (미국, v4 bt2.py 검증)."""
    entry = base["pivot"] * 1.002
    stop_struct = base["stop_low"] * 0.995
    stop_cap = entry * (1 - C.MAX_STOP_PCT)
    stop = max(stop_struct, stop_cap)          # 둘 중 진입가에 더 가까운 값
    height = base["base_high"] - base["base_low"]
    target1 = entry + height                   # 측정 이동
    # 신고가 영역이 아니면 52주/역사적 고점이 저항 -> 목표를 그 아래로 제한
    resistance = hist_high if cap and entry < hist_high * 0.98 else None
    if resistance and resistance > entry:
        target1 = min(target1, resistance)
    target2 = entry + 2 * height
    risk = entry - stop
    rr = (target1 - entry) / risk if risk > 0 else np.nan
    return {"entry": entry, "stop": stop, "stop_pct": risk / entry, "target1": target1,
            "target2": target2, "rr": rr, "resistance": resistance}


def rr_from(price, stop, target):
    """현재가에서 진입할 때의 손익비 (돌파 후 추격 여부 판단용)."""
    return (target - price) / (price - stop) if price > stop else np.nan


def ev_estimate(market, cz):
    """거래당 기대 R (백테스트 평균). 미국은 cz 로 두 구간, 한국은 전체 평균 (표본 적음)."""
    if market == "US":
        e = C.EV_EST["US"]
        return e["high"] if cz >= C.EV_CZ_MIN["US"] else e["low"]
    return C.EV_EST["KR"]["all"]


def position_size(entry, stop, sleeve_krw, risk_pct, fx=1.0):
    """리스크% -> 수량. sleeve_krw는 원화, entry/stop은 현지 통화, fx는 원/현지통화."""
    if risk_pct <= 0 or entry <= stop:
        return {"risk_pct": 0.0, "shares": 0, "amount_krw": 0, "weight": 0.0}
    risk_krw = sleeve_krw * risk_pct
    per_share_risk = (entry - stop) * fx
    shares = int(risk_krw // per_share_risk)
    cap = int(sleeve_krw * C.MAX_POSITION_PCT // (entry * fx))
    shares = min(shares, cap)
    amt = shares * entry * fx
    return {"risk_pct": risk_pct, "shares": shares, "amount_krw": amt,
            "weight": amt / sleeve_krw, "loss_krw": shares * per_share_risk}
