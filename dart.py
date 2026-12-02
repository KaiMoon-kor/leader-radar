"""DART 공시 플래그 (최근 30일). 환경변수 DART_API_KEY 필요, 없으면 건너뜀.

악재: 유상증자, 전환사채(CB), 신주인수권부사채(BW), 교환사채(EB), 감자, 관리종목/불성실공시
호재: 자기주식 취득, 단일판매·공급계약(수주), 무상증자
표시·알림용이며 신뢰도 점수에는 넣지 않는다 (검증 전).
"""
import datetime as dt
import io
import os
import time
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

CACHE = Path(__file__).parent / "data" / "cache"
NEG = ["유상증자결정", "전환사채권발행결정", "신주인수권부사채권발행결정", "교환사채권발행결정", "감자결정",
       "관리종목", "불성실공시", "상장적격성", "거래정지"]
POS = ["자기주식취득결정", "자기주식취득신탁계약체결결정", "단일판매ㆍ공급계약체결", "무상증자결정", "현금ㆍ현물배당결정"]


def key():
    return os.environ.get("DART_API_KEY")


def corp_codes():
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"dart_corp_{dt.date.today():%Y%m%d}.xml"
    if not p.exists():
        r = requests.get("https://opendart.fss.or.kr/api/corpCode.xml", params={"crtfc_key": key()}, timeout=60)
        z = zipfile.ZipFile(io.BytesIO(r.content))
        p.write_bytes(z.read(z.namelist()[0]))
    root = ET.parse(p).getroot()
    return {e.findtext("stock_code").strip(): e.findtext("corp_code")
            for e in root.iter("list") if (e.findtext("stock_code") or "").strip()}


def flags(stock_codes, days=30):
    """{stock_code: [{"date","title","tone"}]}"""
    if not key() or not stock_codes:
        return {}
    try:                                   # 공시는 참고 표시용: DART 장애·요청 한도 초과면 건너뜀 (전체 실행을 멈추지 않게)
        cc = corp_codes()
    except Exception as e:
        print("DART 기업코드 수신 실패 -> 공시 표시 건너뜀:", repr(e)[:120])
        return {}
    end = dt.date.today()
    bgn = end - dt.timedelta(days=days)
    out = {}
    for s in stock_codes:
        c = cc.get(s)
        if not c:
            continue
        try:
            j = requests.get("https://opendart.fss.or.kr/api/list.json",
                             params={"crtfc_key": key(), "corp_code": c, "bgn_de": f"{bgn:%Y%m%d}",
                                     "end_de": f"{end:%Y%m%d}", "page_count": 100}, timeout=20).json()
        except Exception:
            continue
        time.sleep(0.1)
        items = []
        for it in j.get("list", []):
            nm = it["report_nm"].replace(" ", "")
            tone = "악재" if any(k in nm for k in NEG) else "호재" if any(k in nm for k in POS) else None
            if tone:
                d = it["rcept_dt"]
                items.append({"date": f"{d[:4]}-{d[4:6]}-{d[6:]}", "title": it["report_nm"].strip(), "tone": tone})
        if items:
            out[s] = items
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(flags(["007660", "005930"]), ensure_ascii=False, indent=1))
