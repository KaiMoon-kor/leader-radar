"""하락장 대응 플레이북 (2026-12-01 검증 기반, 매매 규칙 v4 와 별개인 '지수 부분' 배분 가이드).

국면 판정 (전날 종가 기준, 미국=SPY / 한국=KOSPI):
  상승장   : 지수 > 200일선 and > 50일선
  조정     : 지수 > 200일선 but < 50일선   (횡보·조정, 아직 하락장 아님)
  하락장   : 지수 < 200일선

근거 (원화 기준 백테스트, bt_defensive2/3.py, bt_usd_shelter*.py, bt_base_cash.py):
- 하락장에 지수(특히 레버리지)를 그대로 두는 것이 가장 나빴다. 미국 2배 '아래 1배' 최대낙폭 −39/−43% (05~14/15~24).
- 원화 현금은 달러 상승 효과(미국 하락장 동안 달러/원 연 +17.5%)를 놓쳐 미국 쪽 낙폭이 오히려 컸다(−44%).
- 대피 자산: 미국 중기채(IEF) 50% + 미국 방어섹터(필수소비재·유틸리티·헬스케어) 50% 가 가장 고르게 낙폭이 낮았다
  (미국 −32/−36%, 코스피 −26/−32%). 금 포함 조합과 차이는 작음.
- 미국 하락장 기간의 80% 는 코스피·코스닥도 하락장 → 한국 자금도 같은 달러 방어 자산으로.
- 50일선 회복 시 일찍 복귀하는 방식은 2005~2024 에 더 나빴다 → 복귀는 200일선 회복 때만.
- 코스닥 지수는 어떤 방식으로도 보유 가치가 낮았다 → 코스닥은 개별 주도주로만.
- 짝수해(미국 중간선거·대선 = 한국 지방선거·총선) 코스닥·코스피 약세: 사후 발견이라 '참고'로만 표시.
"""
from datetime import date

STAGES = ("상승장", "조정", "하락장")
EMOJI = {"상승장": "🟢", "조정": "🟡", "하락장": "🔴"}
MAIN = {"US": ("SPY", "S&P500"), "KR": ("KOSPI", "코스피")}
SHELTER = "미국 중기채(IEF) 50% + 미국 방어섹터(XLP·XLU·XLV) 50%"
SHELTER_NOTE = "국내 상장 ETF로 대신할 때는 환노출형만. 이름에 (H)가 붙은 환헤지형은 달러 효과가 없어 제외."


def stage(info: dict):
    """regime index info {'above50','above200'} -> 국면."""
    if not info or info.get("above200") is None:
        return None
    if not info["above200"]:
        return "하락장"
    return "상승장" if info.get("above50") else "조정"


def stages(regime: dict) -> dict:
    out = {}
    for m, (k, _) in MAIN.items():
        out[m] = stage(((regime.get(m) or {}).get("index") or {}).get(k) or (regime.get(m) or {}).get(k))
    return out


def even_year_caution(d: date | None = None) -> bool:
    d = d or date.today()
    return d.year % 2 == 0 and d.month <= 9


def actions(m: str, st: str) -> list[str]:
    """현재 국면에서 해야 할 일 (사이트·텔레그램 공통)."""
    if st == "하락장":
        a = [f"지수 부분: 레버리지 ETF 전부 정리, 1배 지수도 → {SHELTER}",
             "실행: 이탈 확인 다음 날 장중 한 번에 (종가 판정이라 미루지 않음)",
             "보유 개별주: 손절선·거래량 실린 50일선 이탈 규칙 그대로 (일괄 매도 안 함)"]
        a.append("신규 개별주: 매수 중단 (지수 약세 보류)" if m == "US" else "신규 개별주: 1회 리스크 절반")
        if m == "KR":
            a.append("코스닥 지수 상품은 보유하지 않음")
        a.append(f"복귀: {MAIN[m][1]} 지수가 200일선 위로 올라오면 방어 자산 → 원래 지수 비율 (50일선 회복은 복귀 신호 아님)")
        return a
    if st == "조정":
        return ["아직 하락장 아님: 지수 비율 유지 (50일선 이탈로 줄이는 건 과거에 손해)",
                "레버리지 새로 늘리지 않기, 보유 종목 손절선 다시 확인",
                f"대피 준비: 증권 계좌에서 {SHELTER} 매수 가능 여부·환전 미리 확인"]
    if st == "상승장":
        return ["지수 부분: 설정한 레버리지 비율 유지", "신규 개별주: 신호 나오면 지수에서 빼서 매수"]
    return []


def transition(m: str, prev: str | None, cur: str | None) -> list[str]:
    """국면 전환 알림 (텔레그램). prev 없으면 첫 실행이라 알림 없음."""
    if not prev or not cur or prev == cur:
        return []
    name = MAIN[m][1]
    head = f"🚨 <b>{name} {prev} → {cur}</b>"
    if cur == "하락장":
        kind = "급락형(상승장에서 바로 200일선 이탈): 다음 날 갭 하락이 있어도 계획대로 한 번에 교체" if prev == "상승장" \
            else "조정이 하락장으로 이어짐: 준비해 둔 대로 교체"
        return [head, kind] + [f"• {x}" for x in actions(m, cur)]
    if prev == "하락장":
        return [head, f"• 방어 자산 → {name} 지수 (설정한 레버리지 비율로 복귀)",
                "• 신규 개별주 정상 재개" if m == "US" else "• 개별주 리스크 정상(1회 1~2%)로 복귀"]
    if cur == "조정":
        return [head] + [f"• {x}" for x in actions(m, cur)]
    return [head, "• 50일선 회복: 지수 비율 그대로, 정상 운용"]
