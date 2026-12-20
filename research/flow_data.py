"""돈의 흐름 지표 수집·계산. data/bt/ 캐시. python flow_data.py [kr_foreign]

네 단계 (모두 '그날 알 수 있었던 값'만, 매매는 하루 더 늦게):
1 유동성   연준 H.4.1 (주간, 2002-12~): 총자산 − 재무부 계좌(TGA) − 역레포(RRP) = 순유동성. 수요일 값, 목요일 저녁 발표 → +2일
          연준 H.6 M2 (월간, 1959~): 다음 달 넷째 주 발표 → 월말 + 25일 (계절조정치는 조금씩 수정됨)
          하이일드 채권 펀드(VWEHX, 1980~) ÷ 중기 국채 펀드(VFITX, 1991~) 총수익 비율 = 신용 위험 선호
2 자산 이동 구리/금, 주식(S&P500 총수익 대용 ^GSPC) ÷ 중기국채(VFITX), 신흥국(EEM)/미국(SPY), 원/달러
3 시장 폭   전 종목(미국 1962~ 상폐 없음, 한국 1990~ 2005년 이후 상폐 포함)에서 거래대금 하한(bt3 와 같은 방식) 통과 종목 중
          200일선 위 비율, 50일선 위 비율, 52주 신고가 − 신저가 비율, 상승 종목 비율 10일 평균
          '좁은 상승' = 지수가 200일선 위인데 200일선 위 종목이 절반 미만
4 종목 수급 한국 종목별 외국인 보유율 (네이버, 1996~) → 시장 전체 외국인 보유율 변화(시총 가중 대신 단순 평균), 종목별 20·60일 변화
          (거래량 기반 매집 지표는 flow_study 에서 거래별로 계산)
"""
import io
import pickle
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from bt_data import BT

H = {"User-Agent": "Mozilla/5.0"}
REFRESH = "--refresh" in sys.argv


def _cache(name, fn):
    p = BT / f"{name}.pkl"
    if p.exists() and not REFRESH:
        return pickle.loads(p.read_bytes())
    obj = fn()
    p.write_bytes(pickle.dumps(obj))
    return obj


def _fed_series(rel, names):
    r = requests.get(f"https://www.federalreserve.gov/datadownload/Output.aspx?rel={rel}&filetype=zip", headers=H, timeout=120)
    x = zipfile.ZipFile(io.BytesIO(r.content)).read(f"{rel}_data.xml").decode("utf-8", "ignore")
    out = {}
    for attrs, body in re.findall(r"<kf:Series ([^>]*)>(.*?)</kf:Series>", x, flags=re.S):
        sn = re.search(r'SERIES_NAME="([^"]+)"', attrs).group(1)
        if sn in names and sn not in out:
            obs = re.findall(r'OBS_VALUE="([^"]+)" TIME_PERIOD="([^"]+)"', body)
            s = pd.Series({pd.Timestamp(t): float(v) for v, t in obs if re.match(r"^-?[\d.]+$", v)})
            out[sn] = s.sort_index()
    return out


def fed():
    def fn():
        a = _fed_series("H41", ["RESPPA_N.WW", "RESPPLLDT_N.WW", "RESPPLLR_N.WW", "RESH4R_N.WW"])
        b = _fed_series("H6", ["M2.M"])
        return {"assets": a["RESPPA_N.WW"], "tga": a["RESPPLLDT_N.WW"], "rrp": a["RESPPLLR_N.WW"],
                "reserves": a["RESH4R_N.WW"], "m2": b["M2.M"]}
    return _cache("flow_fed", fn)


def yahoo():
    def fn():
        import yfinance as yf
        out = {}
        for s in ["VWEHX", "VFITX", "HYG", "IEF", "EEM", "SPY", "RSP", "^GSPC", "HG=F", "GC=F", "KRW=X"]:
            d = yf.download(s, period="max", progress=False, auto_adjust=True)["Close"].squeeze().dropna()
            out[s] = d[d > 0]
        return out
    return _cache("flow_yahoo", fn)


def _naver_foreign(code):
    import bt3_data as B3
    for k in range(4):
        try:
            r = requests.get(B3.NAVER.format(kind="item", code=code), headers=H, timeout=30)
            if r.status_code == 200:
                j = r.json()
                break
        except Exception:
            pass
        time.sleep(1 + 2 * k)
    else:
        return None
    if not j:
        return None
    s = pd.Series([x.get("foreignRetentionRate") for x in j], index=pd.to_datetime([x["localDate"] for x in j]), dtype="float64")
    s = s[~s.index.duplicated()].sort_index()
    s = s.where(s > 0)                        # 0 = 기록 없음 (1996-11 이전 등)
    return s.astype("float32") if s.notna().sum() > 60 else None


def kr_foreign():
    """{종목코드: 외국인 보유율 % (일별)} 1996-11~ (네이버). bt3 kr_full 과 같은 종목."""
    def fn():
        import bt3_data as B3
        codes = B3.kr_meta().index.tolist()
        out = {}
        t0 = time.time()
        with ThreadPoolExecutor(4) as ex:
            for i, (c, s) in enumerate(zip(codes, ex.map(_naver_foreign, codes))):
                if s is not None:
                    out[c] = s
                if i % 250 == 0:
                    print(f"  외국인 {i}/{len(codes)} 받음 {len(out)} ({time.time() - t0:.0f}s)", flush=True)
        return out
    return _cache("kr_foreign", fn)


def breadth(m):
    """시장 폭 일별 (그날 종가 기준; 쓰는 쪽에서 하루 늦춤)."""
    def fn():
        import bt3_data as B3
        from bt2 import MIN_VAL
        stocks = B3.kr_full() if m == "KR" else B3.us_full()
        if m == "KR":
            meta = B3.kr_meta()
            stocks = {k: v for k, v in stocks.items() if k in meta.index and not meta.loc[k, "spac"] and not meta.loc[k, "pref"]}
        close = pd.DataFrame({s: d["Close"] for s, d in stocks.items()}).astype("float32")
        vol = pd.DataFrame({s: d["Volume"] for s, d in stocks.items()}).astype("float32")
        dv = (close * vol).rolling(20, min_periods=15).mean()
        del vol
        med = dv.median(axis=1).rolling(250, min_periods=20).mean()
        scale = (med / med.iloc[-250:].mean()).clip(upper=1.0)
        ok = dv.ge(MIN_VAL[m] * scale, axis=0)
        del dv
        n = ok.sum(axis=1)
        f = pd.DataFrame(index=close.index)
        f["n"] = n
        for w in (50, 200):
            ma = close.rolling(w, min_periods=int(w * 0.8)).mean()
            f[f"above{w}"] = ((close > ma) & ok & ma.notna()).sum(axis=1) / ((ok & ma.notna()).sum(axis=1)).clip(lower=1)
            del ma
        hi = close.rolling(252, min_periods=200).max()
        lo = close.rolling(252, min_periods=200).min()
        v = ok & hi.notna()
        f["nhnl"] = (((close >= hi) & v).sum(axis=1) - ((close <= lo) & v).sum(axis=1)) / v.sum(axis=1).clip(lower=1)
        del hi, lo
        ch = close.diff()
        up, dn = ((ch > 0) & ok).sum(axis=1), ((ch < 0) & ok).sum(axis=1)
        f["adv"] = up / (up + dn).clip(lower=1)
        # 동일가중 평균 수익 (집중도 비교용)
        f["ew_ret"] = (close.pct_change(fill_method=None).where(ok).clip(-0.5, 1.0)).mean(axis=1)
        f.loc[n < 100, [c for c in f.columns if c != "n"]] = np.nan
        return f.astype("float64")
    return _cache(f"flow_breadth_{m}", fn)


def kr_foreign_market():
    """시장 외국인 보유율: 유동성 통과 종목 단순 평균의 변화 (종목 구성 변화 영향을 줄이려 종목별 변화의 평균)."""
    def fn():
        fo = kr_foreign()
        F = pd.DataFrame(fo).astype("float32")
        out = pd.DataFrame(index=F.index)
        for w in (20, 60):
            ch = F - F.shift(w)
            out[f"fchg{w}"] = ch.where(ch.abs() < 30).mean(axis=1)            # %p, 종목 평균
        out["n"] = F.notna().sum(axis=1)
        return out.astype("float64")
    return _cache("flow_kr_foreign_mkt", fn)


def flow_daily(m, cal):
    """시장별 돈의 흐름 일별표 (그날 장 마감 뒤 알 수 있었던 값). 쓰는 쪽에서 .shift(1) 로 매매 시점 맞춤."""
    import macro_data as M
    f = pd.DataFrame(index=cal)
    fd = fed()
    lag = lambda s, d: (lambda x: x.reindex(cal.union(x.index)).ffill().reindex(cal))(  # noqa: E731
        pd.Series(s.values, index=s.index + pd.Timedelta(days=d)))
    # 1 유동성
    net = (fd["assets"] - fd["tga"].reindex(fd["assets"].index).fillna(0)
           - fd["rrp"].reindex(fd["assets"].index).fillna(0))
    nl = lag(net, 2)
    f["netliq_chg13w"] = nl / nl.shift(63) - 1
    f["netliq_chg26w"] = nl / nl.shift(126) - 1
    m2 = fd["m2"]
    m2.index = m2.index.to_period("M")
    f["m2_yoy"] = M._monthly_to_daily(m2 / m2.shift(12) - 1, 25, cal)
    f["m2_chg6"] = M._monthly_to_daily(m2 / m2.shift(6) - 1, 25, cal)
    y = yahoo()
    l1 = lambda s: s.reindex(cal.union(s.index)).ffill().reindex(cal)   # noqa: E731
    hy = l1(y["VWEHX"]) / l1(y["VFITX"])
    f["hy_mom3"] = hy / hy.shift(63) - 1
    f["hy_dd"] = hy / hy.rolling(252, min_periods=200).max() - 1
    # 2 자산 이동
    cg = l1(y["HG=F"]) / l1(y["GC=F"])
    f["cu_au_mom3"] = cg / cg.shift(63) - 1
    sb = l1(y["^GSPC"]) / l1(y["VFITX"])
    f["stk_bond_mom6"] = sb / sb.shift(126) - 1
    es = l1(y["EEM"]) / l1(y["SPY"])
    f["em_us_mom6"] = es / es.shift(126) - 1
    krw = l1(y["KRW=X"])
    f["krw_mom3"] = krw / krw.shift(63) - 1
    # 3 시장 폭
    b = breadth(m).reindex(cal)
    for c in ("above50", "above200", "nhnl"):
        f[c] = b[c]
    f["nhnl10"] = b["nhnl"].rolling(10).mean()
    f["adv10"] = b["adv"].ewm(span=10, adjust=False).mean()
    f["above200_chg20"] = b["above200"] - b["above200"].shift(20)
    import bt3
    ic = bt3._index_close(m).reindex(cal).ffill()
    f["idx_above200"] = (ic > ic.rolling(200).mean()).astype(float)
    ew = (1 + b["ew_ret"].fillna(0)).cumprod()
    rel = ew / ic                                                          # 동일가중 ÷ 지수: 내려가면 소수 대형주 쏠림
    f["ew_rel_mom6"] = rel / rel.shift(126) - 1
    # 4 한국 외국인
    if m == "KR":
        fm = kr_foreign_market().reindex(cal)
        f["fchg20"], f["fchg60"] = fm["fchg20"], fm["fchg60"]
    return f


if __name__ == "__main__":
    if "kr_foreign" in sys.argv:
        kr_foreign()
        print("완료")
    else:
        fd = fed()
        for k, v in fd.items():
            print(k, v.index[0].date(), v.index[-1].date(), len(v), v.iloc[-1])
        y = yahoo()
        for k, v in y.items():
            print(k, v.index[0].date(), v.index[-1].date(), len(v))
        for m in ("US", "KR"):
            b = breadth(m)
            print(m, b.dropna().index[0].date(), b.iloc[-1].round(3).to_dict())
