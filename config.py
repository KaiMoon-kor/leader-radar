"""매매 원칙 설정. 숫자만 바꾸면 전체 시스템에 반영됩니다."""

# 계좌 (원화 기준). 실제 금액은 config_local.py(업로드 안 됨)에 두고, 없으면 아래 예시값 사용.
ACCOUNT_KRW_SLEEVE = 10_000_000   # 한국 주식용
ACCOUNT_USD_SLEEVE_KRW = 10_000_000  # 미국 주식용 (원화 환산액, 달러는 환율로 계산)

# 리스크: 각 시장 계좌(슬리브) 대비 1회 최대 손실 비율
MAX_RISK_PCT = 0.02
CONFIDENCE_RISK = [  # (신뢰도 하한, 리스크%)
    (80, 0.02),
    (60, 0.01),
    (40, 0.005),
]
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

# 백테스트(미국 1962~, 한국 2000~)로 검증해 추가한 규칙 — results/backtest/요약.md
US_BLOCK_BELOW_200 = True          # 미국: S&P500(SPY)이 200일선 아래면 신규 매수 보류
KR_RISK_MULT_BELOW_200 = 0.5       # 한국: KOSPI가 200일선 아래면 리스크 절반
KR_MAX_LAST_CONTR = 8.0            # 한국: 마지막 수축 8% 이하만 매수
# ---- 실전 추적·규칙 변경 정책 (track.py / review.py) ----
RULE_VERSION = "v4 2026-11-28"          # 규칙을 바꿀 때마다 올리고 CHANGELOG.md 에 기록
# 손익비 계산 시 1차 목표를 2년 고점에서 자를지. 미국은 자르지 않음 (bt2.py: 학습·검증 모두 개선)
RR_TARGET_CAP = {"US": False, "KR": True}
REVIEW_MIN_TRADES = 50                   # 시장별 현재 버전 종료 거래가 이만큼 쌓이기 전엔 규칙 변경 금지
MIN_DAYS_BETWEEN_CHANGES = 90            # 규칙 변경 최소 간격
# 기대치: 넓은 유니버스 재검증(bt2.py, 2005~, 생존편향 축소, 거래량 확인 50일선 청산)
# 이전 값(US +0.63, KR +2.16)은 현재 S&P500/대형주만 쓴 백테스트라 부풀려져 있었다.
EXPECT = {"US": {"avgR": 0.23, "win": 0.32, "PF": 1.36, "stdR": 2.6},
          "KR": {"avgR": 1.96, "win": 0.25, "PF": 3.41, "stdR": 8.9}}
EXIT_RULE ="손절가 이탈, 또는 거래량이 50일 평균 이상인 날 종가가 50일선 아래로 마감하면 다음 날 시가 매도 (1차 목표는 참고용)"

try:  # 개인 설정 (gitignore)
    from config_local import *  # noqa: F401,F403
except ImportError:
    pass
