# 주도주 레이더

미국·한국 주도주 후보를 찾아 차트로 손익비·매매 시점을 잡고, 내러티브 점수로 비중을 조절하는 분석 보조 도구입니다. 매매 결정과 주문은 직접 하세요.

## 자동 실행
GitHub Actions(`.github/workflows/daily.yml`)가 평일 한국 16:40, 다음날 07:30에 스크리닝을 돌리고 `site/`를 GitHub Pages에 게시합니다. 폰에서 Pages 주소를 열고 홈 화면에 추가하면 앱처럼 쓸 수 있습니다. 계좌 금액은 폰 브라우저에만 저장되고 수량은 화면에서 계산됩니다.

## PC에서 실행
```powershell
powershell -ExecutionPolicy Bypass -File .\run_daily.ps1
```
개인 계좌 금액은 `config_local.py`(업로드 안 됨)에 둡니다.

## 파일
| 파일 | 역할 |
|---|---|
| `config.py` | 리스크, 필터 기준값 (계좌 금액은 `config_local.py`) |
| `data.py` | 시세 수집 (yfinance, FinanceDataReader, WICS 업종) + 하루 캐시 |
| `analysis.py` | 추세 조건, RS, 지그재그 베이스/VCP, 손익비, 수량 계산 |
| `screen.py` | 시장별 스크리닝 |
| `narrative.py` | 실적·수급 메모 (v5부터 점수·비중에는 쓰지 않음, 기대값은 `analysis.ev_estimate`) |
| `valuation.py` | 적정주가 (적정 PER × 선행 EPS, 경기순환·금융은 PBR × BPS) |
| `report.py` | 판단(매수 검토/돌파 대기/관찰/…) + 비중 |
| `build_site.py` | 공개용 데이터 (계좌 금액·수량 제외) |
| `notify.py` | 텔레그램 알림 (Bot API 직접, 시크릿 `TELEGRAM_BOT_TOKEN`·`TELEGRAM_CHAT_ID`) |
| `playbook.py` | 지수 배분 규칙 (200일선·VIX·달력·고물가 → 단기국채) |
| `track.py`, `review.py`, `session.py`, `holdings.py`, `dart.py` | 실전 추적, 월간 점검, 알림 세션 중복 방지, 보유 종목, 공시 |
| `research/` | 연구·백테스트 스크립트 (운영에는 안 쓰임). 아래 참고 |

## 연구 스크립트 (`research/`)
항상 `trade` 폴더에서 `.venv\Scripts\python.exe research\파일.py` 로 실행합니다
(결과 경로가 `results/backtest/` 기준이고, 루트 모듈은 `.venv` 의 `trade_root.pth` 로 불러옴).
| 묶음 | 내용 |
|---|---|
| `bt3_data.py`, `bt3.py`, `bt3_rules.py` | 최대 기간 데이터(미국 1962~, 한국 1990~ 상폐 포함)와 현재 규칙(v5·v6) 검증 |
| `macro_*.py` | 거시 지표 18개 연구 → 고물가 상승 규칙 (`macro_index.py`) |
| `flow_*.py` | 돈의 흐름(유동성·신용·시장 폭·외국인) 연구 — 효과 없음 |
| `bt_dip*.py`, `bt_final.py`, `bt_kosdaq.py`, `bt_yearcycle.py`, `bt_mkt_alloc.py`, `bt_defensive*.py` | 지수 배분 규칙 근거 |
| `bt2*.py`, `bt_ev*.py`, `bt_regime*.py`, `bt_vol*.py` 등 | 이전 버전(v4·v5) 근거 |
| `replay*.py` | 2025~ 실제 시세로 규칙 재현 |
| `bt_value.py` | 적정주가 백테스트 (SEC 재무 2010~) — 효과 없음, 표시 전용 |

데이터 캐시는 `data/bt/`(연구, 수 GB), `data/cache/`(운영, 하루 단위)에 있고 git 에 올리지 않습니다.
API 키는 `config_local.py`(업로드 안 됨)에 둡니다.

## 알려진 제약
- numpy는 2.1.3으로 고정 (Windows 스마트 앱 컨트롤 호환).
- 한국 수급·실적은 네이버 모바일 증권 API, 업종은 WICS.
- 야후는 대량 다운로드 직후 옵션·추정치 요청을 일시 차단할 수 있어, 그때는 중립 점수로 처리합니다.
