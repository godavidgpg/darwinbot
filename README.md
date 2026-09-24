# darwinbot: 돈을 못 벌면 죽는 퀀트 에이전트

[Automaton](https://github.com/Conway-Research/automaton)("돈을 못 벌면 진짜 죽는 AI 에이전트")의 생존 구조를 **퀀트 트레이딩**으로 옮긴 시스템입니다. 정해진 예산을 N개의 에이전트에게 나눠 줍니다. 각 에이전트는 **같은 지갑으로 LLM 비용(자기 생각의 값)과 거래 자금을 모두 충당**합니다.

| Automaton | darwinbot |
|---|---|
| 돈이 떨어지면 죽음 | 지갑이 시작 자금의 절반(`death_equity_fraction`) 아래로 떨어지거나 생각 1회 비용도 없으면 사망 |
| 가치를 만들어야 생존 | 놀고 있는 현금에 연 25% 세금(`idle_cash_tax_annual`, 금고로 감). 가만히 있으면 서서히 죽음 |
| 생존 단계에 따라 싼 모델로 전환 | 시작 자금 대비 85% / 70% 아래로 내려가면 가장 싼 모델, 더 적은 토큰으로 생각 |
| heartbeat | 8% 손실(`revise_drawdown`)이나 15일 무포지션(`stale_days`)이 생기면 스스로 깨어나 전략 교체 |
| 번 돈으로 자식 생성 (최대 3) | 매달(`selection_every`) 성과 1위가 금고 돈으로 자식을 설계. 부모당 최대 3명. 꼴찌 손실 개체는 도태 |
| 한도는 코드에 | 원장이 API 하드캡과 일일 한도를 코드로 강제 (아래 보안 계층) |

**에이전트가 하는 일:** 생각할 때마다 LLM이 서로 다른 가설 4개를 제한된 전략 언어(JSON)로 제안합니다. 각 가설은 무료 로컬 백테스트로 점수를 받고, 가장 좋은 것이 **바로 거래**됩니다. 이때 백테스트는 거래를 막는 관문이 아니라 순위를 매기는 점수로만 씁니다.
- 통계 검증(표본 외 Sharpe, 몬테카를로 무작위 타이밍 검사)까지 통과한 가설은 100% 크기로 거래합니다.
- 통과하지 못한 가설은 30~70% 크기로 시험 운용합니다.
- 거래가 한 번도 일어나지 않았거나, 백테스트에서 돈을 반 토막 낸 규칙만 제외합니다.

**전체 관리부**(`manager.py`)는 돈을 재분배하지 않습니다. 대신 다음을 합니다.
- 태어나는 개체에게 비어 있는 전략 스타일을 배정합니다.
- 다른 개체와 수익 상관이 0.8을 넘는 중복 전략을 거부합니다.
- 한 종목에 전체 자산의 40% 이상 몰리지 않게 막습니다.

## 코인 모드 (`backtests/crypto.yaml`, `deploy/live.yaml`): LLM 호출 0회

- **대상:** 코인 10종(BTC, ETH, SOL, BNB, XRP, ADA, DOGE, AVAX, LINK, LTC)입니다. 시세는 Yahoo 일봉(USD)이고, 수수료 0.1%와 슬리피지 0.05%를 반영합니다.
- **시작 가설:** 공개된 일봉 근거에서 뽑은 규칙 11가지입니다(`seeds.py`). 50일선 추세, Donchian 돌파, 과매도 반등, 트레이딩뷰 Lorentzian 전략의 종가 근사 등이 들어 있습니다. 공격형·중립형·방어형으로 나뉘며, 창업자에게 세 성향을 고르게 배정합니다. 실패한 에이전트도 새 무작위 규칙으로 갈아타므로 비용이 들지 않습니다.
- **번식:** 시작 자금 대비 크게 번 에이전트는 초과 이익을 반으로 나눠 자식 2명을 만듭니다. 두 자식 모두 부모 규칙의 거래 내역을 분석한 결과로 만듭니다.
  - 공격형 자식: 수익을 막은 요인을 풉니다. 익절 폭을 넓히거나, 보유 기간을 늘리거나, 진입 조건을 완화합니다.
  - 방어형 자식: 손실 거래를 가장 많이 걸러 냈을 필터 하나를 추가합니다. 추세, 변동성, 과매수 필터 중에서 부모의 실제 거래로 시뮬레이션해 고릅니다.
  - 분석 근거는 가설 설명에 남습니다.
- **기본값:** $30 = 3명 × $10입니다. 자식 최소 자금은 업비트 최소 주문 금액(5,000원)을 넘는 $4입니다.

## 대상 시장

| | 기본 (`survival.yaml`) | 공격형 (`survival_aggressive.yaml`) |
|---|---|---|
| 자산 | 미국 상장 ETF 8종: SPY, QQQ, IWM, TLT, GLD, XLE, XLF, XLK | 위 8종 + 3배 레버리지 ETF(TQQQ, SOXL, 인버스 SQQQ) + 비트코인·이더리움 |
| 상장 시장 | NYSE Arca·Nasdaq | 코인은 Yahoo Finance 종합 시세(특정 거래소 아님) |
| 시세 | Yahoo Finance 일봉 종가(yfinance). 장 마감 전 봉은 제외 | 같음 |
| 체결 | **가상(페이퍼)**: 종가 + 슬리피지 2bp + 수수료 1bp. 롱 온리, 레버리지 없음(레버리지 ETF 자체는 보유 가능) | 같음 |

현재 **어떤 증권사나 거래소에도 연결돼 있지 않습니다**. 실제 주문은 나가지 않습니다. 대시보드 상단과 실행 로그 첫 줄에도 같은 정보가 표시됩니다.

## 빠른 시작

```powershell
pip install -r requirements.txt
python -m darwinbot init                  # config.yaml 생성 → 예산부터 검토
python -m darwinbot plan                  # 몇 명으로 나눌지 계산 (API 호출 없음)
python -m darwinbot run --fake            # 무료 리허설 (가짜 LLM + 합성 시세)
python -m darwinbot web --fake            # 대시보드 http://127.0.0.1:8765
```

실제 LLM을 쓰려면 `.env`에 `GEMINI_API_KEY=`(무료 등급) 또는 `ANTHROPIC_API_KEY=`를 넣으세요. 이 파일은 git에 올라가지 않습니다. 그 밖의 명령은 `status`, `benchmark`, `verify`, `snapshot`, `stop`, `resume`입니다. 테스트는 `python -m unittest`로 돌리며 과금이 없습니다.

## 백테스트: 시작 시점별로 손해 볼 확률

```powershell
python -m darwinbot --config backtests/survival.yaml windows --fake     # 대조군: 무작위 가설 (무료)
python -m darwinbot --config backtests/survival.yaml windows            # Gemini 무료 등급
python -m darwinbot --config backtests/survival_aggressive.yaml windows
```

최근 약 4.5년 안에서 시작일을 바꿔 가며 $100로 1년씩 투자하는 8개 구간을 따로 돌립니다. 그리고 손실 구간 비율, 최악 손실, SPY 단순 보유 대비 성과를 집계합니다.

- **블라인드 모드(기본):** LLM은 과거 시장이 어떻게 흘러갔는지 알고 있습니다. 그래서 백테스트 중에는 날짜를 "N일째"로, 티커를 `ASSET_A`처럼 익명으로 바꾸고, 자산 종류만 알려 줍니다.
- **비교 기준:** 무작위 가설과 단순 보유를 모두 이겨야 LLM이 가치를 더한다고 볼 수 있습니다.

## 추가 과금을 막는 보안 계층

1. **제공자 콘솔:** 가장 강력한 보장입니다.
   - Anthropic: 전용 워크스페이스에 지출 한도를 걸고, 자동 충전을 끈 선불 크레딧만 넣습니다.
   - Gemini: 결제가 연결되지 않은 프로젝트의 키를 씁니다.
2. **원장(`ledger.py`):** 복식부기, 정수 마이크로달러, 해시 체인으로 기록합니다.
   - 예산과 API 하드캡은 처음 실행할 때 DB에 고정됩니다. 설정 파일로는 낮출 수만 있고, 올리려면 `topup --confirm "..."` 명령이 필요합니다.
   - 매 스텝 불변식을 검사하고, 깨지면 즉시 중단합니다.
3. **게이트웨이(`llm_gateway.py`):** API 키를 아는 유일한 모듈입니다.
   - 호출 **전에** 최악 비용을 예약하고, 한도를 넘으면 요청 자체를 보내지 않습니다.
   - SDK 자동 재시도는 끕니다. 과금 여부를 모르는 실패는 전액 청구로 처리합니다.
   - 실비가 예약을 넘으면 킬 스위치가 켜집니다.
   - 허용된 모델만 쓰고, 도구는 쓰지 않습니다.
4. **행동 제한:** LLM은 코드를 만들거나 실행할 수 없고, 화이트리스트 지표로 된 JSON만 냅니다. 모든 수치는 범위 안으로 강제됩니다. 돈은 이동만 할 뿐 생성되지 않으며, 개체 수와 세대 수에 상한이 있습니다.
5. **거래:** 기본은 페이퍼입니다. 업비트 실주문은 `arm-live`(확인 문구와 원화 한도 고정)와 `upbit-sync --live`가 둘 다 있어야 나갑니다(아래 업비트 절).

## 컴퓨터가 꺼져 있어도 돌리기 (GitHub Actions)

`.github/workflows/darwinbot.yml`이 평일 22:30 UTC(한국시간 07:30, 미국 장 마감 후)에 `deploy/live.yaml`로 하루치를 처리합니다. 원장은 `state` 브랜치에 저장되며, 이 브랜치를 지우면 하드캡 기록도 사라지니 지우지 마세요.

**설정 방법:**
1. 비공개 저장소에 push 합니다.
2. Settings → Secrets에 `GEMINI_API_KEY`를 추가합니다.
3. Actions 탭에서 수동으로 한 번 실행해 봅니다.

결과는 실행마다 `dashboard` 아티팩트의 `snapshot.html`로 봅니다. 멈추려면 `STOP` 파일을 커밋하거나 워크플로를 Disable 하세요.

## 업비트 실거래 (`upbit.py`)

에이전트들의 페이퍼 장부가 원본이고, 업비트 계좌는 그 장부의 코인 비중을 따라가도록 맞춥니다(거울 방식). 기본은 **테스트 주문**입니다. 업비트가 실제와 똑같이 검증하지만 주문은 나가지 않습니다.

1. **업비트 API 키 발급:** 권한은 `자산조회`, `주문조회`, `주문하기`만 켜세요. **`출금하기`는 절대 켜지 마세요.** 허용 IP에는 봇을 돌릴 PC의 고정 IP를 등록합니다. GitHub Actions는 IP가 바뀌어서 실주문에 쓸 수 없습니다.
2. `.env`에 키를 넣습니다: `UPBIT_ACCESS_KEY=...`, `UPBIT_SECRET_KEY=...`
3. 키가 제대로 됐는지 확인합니다(테스트 주문만 나감):
   ```powershell
   python -m darwinbot --config deploy/live.yaml upbit-check
   ```
4. 매일 한국시간 09:30 이후에 실행합니다(모의):
   ```powershell
   python -m darwinbot --config deploy/live.yaml run
   python -m darwinbot --config deploy/live.yaml upbit-sync
   ```
5. 실주문으로 전환합니다. 운용 한도(원화)를 원장에 고정한 뒤 `--live`를 붙입니다.
   ```powershell
   python -m darwinbot --config deploy/live.yaml arm-live --capital-krw 125000 --confirm "I ACCEPT REAL LOSSES UP TO 125000 KRW"
   python -m darwinbot --config deploy/live.yaml upbit-sync --live
   ```
   `disarm-live`로 언제든 실주문을 잠글 수 있고, `STOP` 파일은 주문 직전마다 확인합니다.

**안전장치:**
- 봇이 직접 산 수량만 팝니다. 계좌에 원래 있던 코인은 건드리지 않습니다.
- 운용 한도를 넘어 사지 않습니다.
- 5,000원 미만 주문은 건너뜁니다.
- 모든 주문은 원장(`live_orders`)에 기록됩니다.

**알아 둘 차이:** 신호는 Yahoo 달러 일봉 종가 기준이고, 실제 체결은 실행 시점의 업비트 원화 시세입니다. 그 사이의 가격 차이와 김치 프리미엄만큼 페이퍼와 실계좌 성과가 벌어질 수 있습니다.

## 파일

| 경로 | 역할 |
|---|---|
| `ledger.py` · `llm_gateway.py` · `gemini.py` · `pricing.py` · `safety.py` | 돈과 API 안전장치 |
| `agent.py` · `evolution.py` · `manager.py` · `allocator.py` · `genome.py` | 생존 루프: 생각·거래·사망·선택·관리부·할당 |
| `strategy.py` · `backtest.py` · `market.py` · `broker.py` | 전략 언어, 백테스트, 시세, 페이퍼 체결 |
| `orchestrator.py` · `windows.py` · `report.py` · `dashboard.py` · `web/` | 실행 루프, 구간 백테스트, 리포트, 대시보드 |
| `backtests/*.yaml` · `deploy/live.yaml` · `.github/workflows/` | 백테스트와 클라우드 설정 |
| `CLAUDE.md` | 이 저장소의 코드 규칙 (ponytail) |
