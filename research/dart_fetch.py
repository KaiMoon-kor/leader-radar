"""한국 실적 공시 자료 수집 (GitHub Actions 에서만 실행, 키는 저장소 비밀값). -> out/*.csv.gz
 1) out/filings.csv.gz : 공정공시(I002) 중 실적 관련 + 정기보고서(A001~A003) 제출일. 2010~
 2) out/accounts.csv.gz: 다중회사 주요계정 (매출액·영업이익·당기순이익), 2015~ 분기별
연도 하나씩: python research/dart_fetch.py 2019 (DART 응답이 호출당 8~28초라 연도별 작업으로 나눔. 2015·2016 이익은 첫 실행에서 받음)
키가 기록에 남지 않도록 예외 내용은 출력하지 않는다(주소에 키가 들어 있음). 연도당 호출 상한 520 (17개 연도 합계 9,000 이내).
"""
import csv
import datetime as dt
import gzip
import io
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import requests

KEY = os.environ["DART_API_KEY"]
B = "https://opendart.fss.or.kr/api/"
OUT = Path("out")
OUT.mkdir(exist_ok=True)
MAX = 520
S = requests.Session()
n = [0, 0.0]


def call(path, raw=False, **p):
    if n[0] >= MAX:
        raise SystemExit("호출 상한 도달")
    for k in range(4):
        w = n[1] + 0.2 - time.time()
        if w > 0:
            time.sleep(w)
        n[0] += 1
        n[1] = time.time()
        try:
            r = S.get(B + path, params={"crtfc_key": KEY, **p}, timeout=40)
            if raw:
                return r.content
            j = r.json()
        except Exception as e:
            print("재시도", path, type(e).__name__, flush=True)
            time.sleep(5 * (k + 1))
            continue
        if j.get("status") == "020":
            raise SystemExit("DART 하루 한도 초과")
        return j
    raise SystemExit(f"DART 접속 실패: {path}")               # 빈 파일이 '성공'으로 남지 않게 작업을 실패로 끝낸다 (2026-12-24 2011년이 그랬음)


def filings(end, y):
    rows = 0
    with gzip.open(OUT / f"filings_{y}.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "rcept_no", "corp_code", "stock_code", "corp_cls", "corp_name", "kind", "report_nm"])
        if True:
            for q in range(4):
                a = dt.date(y, 3 * q + 1, 1)
                b = min(dt.date(y + (q == 3), (3 * q + 3) % 12 + 1, 1) - dt.timedelta(days=1), end)
                if a > end:
                    continue
                for kind in ("I002", "A001", "A002", "A003"):
                    page, total = 1, 1
                    while page <= total:
                        j = call("list.json", bgn_de=f"{a:%Y%m%d}", end_de=f"{b:%Y%m%d}", pblntf_detail_ty=kind, page_no=page, page_count=100)
                        if j.get("status") != "000":
                            if j.get("status") != "013":
                                print(y, q + 1, kind, "상태", j.get("status"), flush=True)
                            break
                        total = int(j["total_page"])
                        for r in j["list"]:
                            if r["corp_cls"] not in ("Y", "K", "E") or (kind == "I002" and "실적" not in r["report_nm"]):
                                continue
                            w.writerow([r["rcept_dt"], r["rcept_no"], r["corp_code"], r["stock_code"].strip(), r["corp_cls"], r["corp_name"], kind, re.sub(r"\s+", " ", r["report_nm"])])
                            rows += 1
                        page += 1
            print(y, "공시", rows, "호출", n[0], flush=True)


def accounts(y):
    z = zipfile.ZipFile(io.BytesIO(call("corpCode.xml", raw=True)))
    root = ET.fromstring(z.read(z.namelist()[0]))
    corp = {e.findtext("corp_code"): e.findtext("stock_code").strip() for e in root.iter("list") if (e.findtext("stock_code") or "").strip()}
    codes = sorted(corp)
    print("종목코드 있는 회사", len(codes), flush=True)
    rows = 0
    with gzip.open(OUT / f"accounts_{y}.csv.gz", "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["corp_code", "stock_code", "year", "reprt", "rcept_no", "fs", "account", "q_amt", "cum_amt", "prev_q_amt", "prev_cum_amt"])
        if True:
            for rep in ("11013", "11012", "11014", "11011"):
                for i in range(0, len(codes), 100):
                    j = call("fnlttMultiAcnt.json", corp_code=",".join(codes[i:i + 100]), bsns_year=str(y), reprt_code=rep)
                    for r in j.get("list", []) if j.get("status") == "000" else []:
                        if r.get("sj_div") == "IS" and r.get("account_nm", "").replace(" ", "") in ("매출액", "영업이익", "당기순이익", "당기순이익(손실)", "영업이익(손실)"):
                            w.writerow([r["corp_code"], corp.get(r["corp_code"], r.get("stock_code", "")), y, rep, r.get("rcept_no"), r.get("fs_div"), r["account_nm"].replace(" ", ""),
                                        r.get("thstrm_amount", ""), r.get("thstrm_add_amount", ""), r.get("frmtrm_amount", ""), r.get("frmtrm_add_amount", "")])
                            rows += 1
            print(y, "계정", rows, "호출", n[0], flush=True)


if __name__ == "__main__":
    today = dt.date.today()
    try:
        year = int(sys.argv[1])
        filings(today, year)
        if year >= 2017:
            accounts(year)
    finally:
        print("총 호출", n[0], {p.name: p.stat().st_size // 1024 for p in OUT.iterdir()}, flush=True)
