"""매매 원칙 설정. 숫자만 바꾸면 전체 시스템에 반영됩니다."""

# 계좌 (원화 기준). 실제 금액은 config_local.py(업로드 안 됨)에 두고, 없으면 아래 예시값 사용.
ACCOUNT_KRW_SLEEVE = 10_000_000   # 한국 주식용
ACCOUNT_USD_SLEEVE_KRW = 10_000_000  # 미국 주식용 (원화 환산액, 달러는 환율로 계산)

# 리스크: 각 시장 계좌(슬리브) 대비 1회 최대 손실 비율 (v5: 신뢰도 차등 폐지 -> 기대값 기준)
# bt_ev_portfolio.py (미국 2005~): 기대값 낮은 거래 제외 + 1% 가 연 10.9% / 최대낙폭 -30% / 샤프 0.70 으로
# 균등 1%(6.2%/-57%/0.41), 1.5%(12.6%/-43%/0.69) 보다 위험 대비 성과가 가장 좋았다.
RISK_PCT = {"US": 0.01, "KR": 0.01}
# 기대값(EV) 지표 cz = 마지막 수축 깊이 ÷ ATR%(20일). 미국만 (한국은 표본 44건이라 미적용)
# bt_ev.py: 학습 구간 40% 분위수 1.77. 이 아래는 2005~14 +0.20R / 2015~24 -0.00R / 2025~ -0.23R,
# 이상은 +0.50 / +0.48 / +0.12R (세 구간 모두 위). 마지막 눌림이 평소 흔들림 수준이면 손절이 노이즈에 걸린다.
EV_CZ_MIN = {"US": 1.77}
# 2026-12-24 감사(audit_live.py): 매일 신호·돌파 포함 = 실제 운영 방식 그대로 다시 계산한 값. 이전 값(미국 0.41, 한국 0.48)은 주말 신호만 쓴 백테스트
# 2026-12-26 다시 계산 (research/live_engine.py, 지금 규칙 전부, 2005~): 미국은 상승장 신호만, 한국은 매일 위험 등급
EV_EST = {"US": {"high": 0.18, "low": 0.18, "n_high": 3513, "n_low": 3513},
          "KR": {"all": 0.52, "n": 1336}}      # 거래당 기대 R (한국은 상폐 포함)
# 진입 주문 (백테스트와 동일): 진입가 = 피벗 × 1.002, 신호 후 5거래일 유효, 시가가 진입가 +3% 넘게 뜨면 매수 안 함
ENTRY_MAX_GAP = 0.03
ENTRY_VALID_DAYS = 5
MAX_POSITION_PCT = 0.25   # 한 종목 최대 비중 (슬리브 대비)
MAX_POSITIONS = 8

# 유니버스
US_MIN_MCAP = 2e9
US_MIN_DOLLAR_VOL = 20e6
KR_MIN_MCAP = 3_000e8      # 3천억
KR_MIN_VALUE = 50e8        # 50억 (20일 평균 거래대금)

# 주도주 필터
RS_MIN = 80                # 상대강도 백분위
MAX_FROM_HIGH = 0.25       # 52주 고가 대비 최대 하락폭
MIN_FROM_LOW = 0.30        # 52주 저가 대비 최소 상승폭

# 셋업
NEAR_PIVOT = 0.03          # 피벗 3% 이내 = 근접
EXTENDED = 0.05            # 피벗 +5% 초과 = 연장 (추격 금지)
BREAKOUT_VOL_MULT = 1.5    # 돌파일 거래량 / 50일 평균
MAX_STOP_PCT = 0.08        # 손절폭 상한
MIN_RR = 3.0               # 최소 손익비
RR_FILTER = {"US": True, "KR": False}   # v6: 한국은 손익비 필터 없음 (bt3_rules.py, 1990~ 상폐 포함 검증)

# 백테스트(미국 1962~, 한국 2000~)로 검증해 추가한 규칙 — results/backtest/요약.md
US_BLOCK_BELOW_200 = True          # 미국: S&P500 지수(^GSPC, 백테스트와 같은 지수)가 200일선 아래면 신규 매수 보류
# v6.5 (2026-12-26 사용자 승인): 미국은 상승장(S&P500 200일선·50일선 모두 위)에서만 신규 매수. 조정장도 보류.
# 근거: research/stage_check.py — 지금 규칙 2005~ 조정장 거래 +0.05R vs 상승장 +0.19R, 미국 개별주만 굴린 계좌 0.7% -> 6.8%
US_BUY_ONLY_BULL = True
KR_RISK_MULT_BELOW_200 = 0.5       # 한국: KOSPI가 200일선 아래면 리스크 절반
KR_MAX_LAST_CONTR = 8.0            # 한국: 마지막 수축 8% 이하만 매수
# ---- 실전 추적·규칙 변경 정책 (track.py / review.py) ----
# 매수 신호를 내지 않고 참고용으로만 보여 줄 시장 (미국: 재검증 끝날 때까지, 사용자 지시 2026-12-24)
REF_ONLY = {"US": True, "KR": False}
# v6.4: 위험 4·5등급 제외는 코스피 종목만(KS). 코스닥 종목(KQ)은 등급을 표시만 하고, 코스닥 지수 보유 기간(playbook.kosdaq_hold)에만 매수
RISK_BOARDS = ("KS",)
KQ_STOCK_IN_SEASON = True
RULE_VERSION = "v6.5 2026-12-26"          # 규칙을 바꿀 때마다 올리고 CHANGELOG.md 에 기록
# 손익비 계산 시 1차 목표를 2년 고점에서 자를지. 미국은 자르지 않음 (bt2.py: 학습·검증 모두 개선)
RR_TARGET_CAP = {"US": False, "KR": True}
REVIEW_MIN_TRADES = 50                   # 시장별 현재 버전 종료 거래가 이만큼 쌓이기 전엔 규칙 변경 금지
MIN_DAYS_BETWEEN_CHANGES = 90            # 규칙 변경 최소 간격
# 기대치: 넓은 유니버스 재검증(bt2.py, 2005~, 생존편향 축소, 거래량 확인 50일선 청산)
# 이전 값(US +0.63, KR +2.16)은 현재 S&P500/대형주만 쓴 백테스트라 부풀려져 있었다.
# v5 판단 기준은 승률이 아니라 기대값(거래당 평균 R). 미국은 cz>=1.77 거래 784건 기준.
EXPECT = {"US": {"avgR": 0.18, "win": 0.31, "PF": 1.29, "stdR": 2.5},   # 2026-12-26 research/live_engine.py
          "KR": {"avgR": 0.52, "win": 0.29, "PF": 1.77, "stdR": 4.3}}   # 〃 1,336건 (상폐 포함)
EXIT_RULE ="손절가 이탈, 또는 거래량이 50일 평균 이상인 날 종가가 50일선 아래로 마감하면 다음 날 시가 매도 (1차 목표는 참고용)"

try:  # 개인 설정 (gitignore)
    from config_local import *  # noqa: F401,F403
except ImportError:
    pass
