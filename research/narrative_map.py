"""미래 이야기 지도 -> 후보 종목. python research/narrative_map.py

구조 (사용자 승인 2026-12-21):
  1) 과거 주도 섹터의 공통 논리 (narrative_cases.py 사례집): 큰 변화 -> 수요 폭증 -> 공급 병목이 돈을 번다,
     새 소비 플랫폼, 거대 수요국·정책, 지정학·안보, 사이클 바닥 공급 부족, 기술 돌파.
  2) 지금의 큰 이야기마다 '다음 병목' 가설을 적는다 (아래 STORIES, 2026-12 웹 조사 + 논리. 백테스트 불가 = 가설).
  3) 가설 업종 중 데이터가 확인해 주는 곳: 업종 선행 신호 P5 (6개월 안 주도 될 확률 1.8배, 한·미 세 구간 일관).
  4) 종목은 레이더(site/data/latest.json) 후보 중 그 업종·키워드에 걸리는 것. 매수 여부는 레이더 규칙(상태·손익비)이 정한다.
출력: results/backtest/narrative_map.md
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "backtest"

# 논리 구조 유형: 병목 / 플랫폼 / 수요국·정책 / 안보 / 사이클 / 기술돌파
STORIES = [
    {"이야기": "AI 2막: 칩에서 전력·전력망으로", "유형": "병목",
     "논리": "AI 투자 계속 -> 데이터센터 전력 부족(모건스탠리: 2026 5GW -> 2028 41GW 부족) -> 발전·변압기·전선·냉각이 다음 병목",
     "확인": "전력기기 수주잔고, 데이터센터 전력 계약, 공시 'power demand' 언급 증가",
     "반증": "AI 설비투자 축소 발표, 전력기기 수주 둔화",
     "US": ["전기 부품 및 장비", "중전기장비", "전력 회사", "민자 발전 사업", "건설 및 엔지니어링", "복합 유틸리티"],
     "KR": ["자본재", "유틸리티"], "kw": ["전력", "전기", "변압", "전선", "일렉트릭", "에너지", "Vernova", "Power"]},
    {"이야기": "AI 2막: 광통신·네트워크", "유형": "병목",
     "논리": "GPU 사이 데이터 이동이 새 병목 -> 광트랜시버·스위치·네트워크 장비",
     "확인": "광모듈 업체 매출 가이던스 상향", "반증": "하이퍼스케일러 설비투자 감속",
     "US": ["통신 및 네트워킹", "전자 장비 및 부품"], "KR": ["기술하드웨어와장비"], "kw": ["광", "네트워크", "옵티", "Optical"]},
    {"이야기": "AI 3막: 쓰는 쪽 (소프트웨어·보안)", "유형": "플랫폼",
     "논리": "인프라 투자 다음은 AI로 돈 버는 기업 -> SW·보안 (국내 증권가 '2027 SW·보안' 기사)",
     "확인": "SW 기업 AI 매출 비중·가이던스 상향", "반증": "AI가 SW 가격을 깎는다는 이야기(대체 우려) 확산",
     "US": ["소프트웨어", "IT 서비스 및 컨설팅", "온라인 서비스"], "KR": ["소프트웨어와서비스"], "kw": []},
    {"이야기": "메모리 슈퍼사이클 연장 (또도체)", "유형": "사이클",
     "논리": "HBM·서버 메모리 공급 부족 지속 -> 메모리·장비. 단 증권가 10곳 중 8곳이 꼽음 = 이미 대중화",
     "확인": "메모리 가격, 장비 수주", "반증": "AI 자금조달 경색 -> 반도체 이익 전망 하향",
     "US": ["반도체", "반도체 장비 및 테스트"], "KR": ["반도체와반도체장비"], "kw": []},
    {"이야기": "K-소비재 수출 (화장품·식품)", "유형": "수요국·정책",
     "논리": "미국·유럽 등에서 K-뷰티·K-푸드 수요 -> ODM·브랜드 수출 증가",
     "확인": "화장품·식품 수출 통계(관세청 월간)", "반증": "수출 증가율 둔화, 관세",
     "US": [], "KR": ["내구소비재와의류", "식품,음료,담배", "가정용품과개인용품"], "kw": ["콜마", "코스", "화장품", "뷰티", "푸드", "식품"]},
    {"이야기": "방산·안보 (유럽 재무장)", "유형": "안보",
     "논리": "유럽·중동 재무장 예산 -> K방산 수출, 미 방산",
     "확인": "수출 계약 공시", "반증": "휴전·국방예산 삭감",
     "US": ["항공우주 및 방위"], "KR": ["자본재"], "kw": ["에어로", "방산", "LIG", "현대로템", "한화시스템"]},
    {"이야기": "바이오 기술수출·비만약", "유형": "기술돌파",
     "논리": "플랫폼 기술수출·비만약 후속 -> 바이오",
     "확인": "기술수출 계약 공시, 임상 결과", "반증": "임상 실패·약가 인하 정책",
     "US": ["생명 공학 및 의학 연구", "제약"], "KR": ["제약과생물공학"], "kw": []},
    {"이야기": "주주환원·금융 (밸류업)", "유형": "수요국·정책",
     "논리": "한국 밸류업 정책·배당 과세 -> 은행·보험·지주",
     "확인": "자사주 소각·배당 확대 공시", "반증": "정책 후퇴",
     "US": [], "KR": ["은행", "보험", "증권", "다각화된금융"], "kw": ["금융지주"]},
]

ACT_OK = {"매수 검토", "매수 검토(거래량 확인)", "돌파 대기", "관찰"}


def main():
    try:                                   # 매일 GitHub Actions가 만드는 최신 레이더 (로컬 사본은 오래될 수 있음)
        import requests
        d = requests.get("https://kaimoon-kor.github.io/leader-radar/data/latest.json", timeout=30).json()
    except Exception:
        d = json.loads((ROOT / "site" / "data" / "latest.json").read_text(encoding="utf-8"))
    c = pd.DataFrame(d["candidates"])
    sig = {}
    for m in ("KR", "US"):
        f = OUT / f"leader_signals_now_{m}.csv"
        if f.exists():
            s = pd.read_csv(f, index_col=0, encoding="utf-8-sig")
            sig[m] = s
    lines = [f"# 미래 이야기 지도 → 후보 ({d['date']})", "",
             "가설 목록이다. 백테스트로 증명된 예측이 아니다. 매수는 레이더 규칙(상태·손익비·손절)이 결정한다.",
             "업종 신호 P5 = 3개월 초기 모멘텀 + 업종 안 폭 급증/신고가 확산 + 거래대금 과열 아님 (과거 6개월 안 주도 섹터가 될 확률 약 1.8배).", ""]
    for s in STORIES:
        lines += [f"## {s['이야기']}  ·  {s['유형']}", f"- 논리: {s['논리']}", f"- 확인 지표: {s['확인']}", f"- 반증 조건: {s['반증']}"]
        for m in ("US", "KR"):
            inds = s[m]
            if not inds and not (m == "KR" and s["kw"]):
                continue
            st = []
            if m in sig:
                for ind in inds:
                    if ind in sig[m].index:
                        r = sig[m].loc[ind]
                        tags = [('과열' if k.startswith('거래대금') else k.split()[0]) for k in sig[m].columns[:6] if r[k] == 1]
                        st.append(f"{ind}({', '.join(tags)}; 3개월 {r['3개월 상대%']:+.0f}%{', 주도 중' if r['주도 중'] else ''})")
            lines.append(f"- {m} 업종 신호: " + ("; ".join(st) if st else "신호 없음"))
            x = c[c["market"] == m]
            sel = x["sector"].isin(inds)
            if m == "KR" and s["kw"]:
                sel = sel | x["name"].fillna("").str.contains("|".join(s["kw"]))
            x = x[sel].sort_values("rs", ascending=False)
            if len(x):
                for _, r in x.head(8).iterrows():
                    flag = "★" if r["action"] in ACT_OK else ""
                    lines.append(f"  - {flag}{r['name']} ({r['symbol']}) {r['sector']} · RS {r['rs']:.0f} · {r['action']} · 손익비 {r['rr'] if pd.notna(r['rr']) else '-'}")
            else:
                lines.append("  - 레이더 후보 없음")
        lines.append("")
    lines += ["## 데이터가 먼저 가리키는 업종 (P5 켜짐, 아직 이야기 없음 — 왜 오르는지 찾아볼 곳)"]
    for m, s in sig.items():
        col = [k for k in s.columns if k.startswith("P5")][0]
        on = s[(s[col] == 1)].index.tolist()
        lines.append(f"- {m}: " + (", ".join(on) if on else "없음"))
    (OUT / "narrative_map.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
