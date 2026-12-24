"""화면만 배포할 때 쓰는 데이터 준비 (site.yml). 시세를 다시 받지 않는다.

  python site_only.py live          현재 공개 사이트의 데이터를 그대로 사용
  python site_only.py dir <폴더>    과거 실행의 Pages 산출물(data/ 포함 폴더)에서 데이터를 가져옴
NaN 등 잘못된 값은 build_site.dump 가 정리하고, latest.json 이 없으면 실패한다.
"""
import json
import sys
from pathlib import Path

import requests

import build_site as B

FILES = ("latest.json", "prices.json", "dropped.json", "narrative_charts.json")
LIVE = "https://kaimoon-kor.github.io/leader-radar/data/"


def regate(o):
    """이미 만든 데이터에 현재 미국 매수 기준(S&P500 지수)을 다시 적용. 보류로만 바꾸고, 보류를 풀지는 않는다."""
    import datetime as dt
    import data as D
    bar = next((c["chart"]["d"][-1] for c in o["candidates"] if c["market"] == "US" and c.get("chart")), None)
    if not bar:
        return
    y = int(o["date"][:4]) - (1 if bar > o["date"][5:] else 0)
    g = o["stock_gate"] = D.stock_gate(dt.date(y, int(bar[:2]), int(bar[3:])).isoformat())
    n = 0
    if g["above200"] is not True:
        for c in o["candidates"]:
            if c["market"] == "US" and c["action"] in ("매수 검토", "매수 검토(거래량 확인)", "돌파 대기"):
                c["action"], c["risk_pct"] = "지수 약세 보류", 0.0
                n += 1
    import analysis as A
    import config as C
    for c in o["candidates"]:                        # 재검증 중인 시장은 참고용, 기대값·규칙 표시는 현재 설정으로
        if C.REF_ONLY.get(c["market"]) and c["action"] in ("매수 검토", "매수 검토(거래량 확인)", "돌파 대기"):
            c["action"], c["risk_pct"] = "참고용", 0.0
        if c.get("ev") is not None:
            c["ev"] = A.ev_estimate(c["market"], c.get("cz") or float("nan"))
    import risk_model as RM
    kr = RM.saved()
    for c in o["candidates"]:                        # 한국 위험 등급 (없는 데이터면 마지막 등급으로 채움)
        if c["market"] == "KR":
            c["risk"] = c.get("risk") or kr.get(c["symbol"])
            if (c["risk"] or {}).get("grade", 0) > RM.MAX_GRADE and c["action"] in ("매수 검토", "매수 검토(거래량 확인)", "돌파 대기"):
                c["action"], c["risk_pct"] = "위험 제외", 0.0
    o["rules"].update(ev=C.EV_EST, expect=C.EXPECT, version=C.RULE_VERSION, ref_only=C.REF_ONLY)
    print("미국 매수 기준", g, "| 보류로 바꾼 종목", n)


def strong(o):
    """'내러티브 없는 강한 업종' 목록이 없는 데이터면 저장된 업종 신호로 채운다."""
    nar = o.get("narrative")
    if not nar or nar.get("strong"):
        return
    import pandas as pd
    import story as ST
    sv = json.loads((B.ROOT / "track" / "industry_signals.json").read_text(encoding="utf-8"))
    sig = {m: pd.DataFrame(v["rows"]).T for m, v in sv.items()}
    nar["strong"] = ST.strong_unmapped(pd.DataFrame(o["candidates"]), sig, nar["tags"])


def main():
    for f in FILES:
        try:
            if sys.argv[1] == "live":
                r = requests.get(LIVE + f, timeout=60)
                r.raise_for_status()
                o = json.loads(r.content.decode("utf-8"))
            else:
                o = json.loads((Path(sys.argv[2]) / "data" / f).read_text(encoding="utf-8"))
        except Exception as e:
            if f == "latest.json":
                raise
            print("건너뜀", f, repr(e)[:120])
            continue
        if f == "latest.json":
            o["sectors"] = {m: [s for s in v if isinstance(s.get("sector"), str)] for m, v in o["sectors"].items()}
            regate(o)
            strong(o)
        B.dump(f, o)
        print("데이터", f, o.get("date", "") if isinstance(o, dict) else len(o))


if __name__ == "__main__":
    main()
