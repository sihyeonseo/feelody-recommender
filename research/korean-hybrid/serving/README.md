# Feelody · 한 곡 검색과 혼잡 대응

한국어 일기로 K-pop 한 곡을 고르는 로컬 FastAPI 시연입니다. 검색과 운영 동작을 한 화면에서 확인할 수 있습니다. 실제 서비스 트래픽을 받지 않았으며 이 버전은 AI 도구를 활용해 원본과 분리해 개발·검증했습니다.

## 공개 코드로 확인할 수 있는 범위

이 디렉터리에서 Python 3.12로 아래 명령을 실행합니다. 모의 워커로 장애를 재현하는 테스트와 실제 CPU 측정 로그의 검산을 구분했습니다. 실제 추천에는 비공개 키트가 필요합니다. 개인용 실행 안내에서 언급하는 ZIP과 Windows 실행기는 이 저장소에 포함되지 않습니다.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python tests/verify_report.py
```

## 원본 키트 보유자용 실행 방법

private/feelody_live_model_kit.zip을 배치하고 아래의 Python 명령 중 하나를 실행하세요. 가상환경은 폴더 안의 .feelody에 생성합니다. Python 3.12 또는 3.13 64비트를 사용하세요. 실제 실행 검증 환경은 Linux Python 3.12 CPU입니다. 첫 실행은 인터넷과 여유 디스크 공간이 필요합니다. 같은 포트를 쓰므로 모드 변경 전 기존 터미널에서 Ctrl+C로 종료하세요.

| 시작 파일 | 실행 내용 | 목적 |
|---|---|---|
| python start.py | 기존 가사 2,242개 그룹에 실제 문자 BM25 적용 | 대용량 모델 다운로드 없이 화면과 API 확인 |
| python start.py --hybrid | E5-large 30곡과 BM25 1곡을 합치고 KURE-nano로 재순위화 | 면접 시연, 부하 테스트, 빠른 검색 전환 |

Hybrid는 공개 가중치와 토크나이저 약 2.9GB를 처음 내려받습니다. 패키지와 캐시 공간은 별도로 필요합니다. 일기와 가사는 모델 다운로드 요청에 포함하지 않습니다. 모델을 한 번 준비한 뒤에는 서버 시작 시 로컬 파일만 읽습니다. 실행 전에 네트워크 연결 상태에서 설치를 마쳐 두세요. CPU에 따라 한 곡 추천에 수십 초가 걸릴 수 있습니다. 화면 오른쪽 위에 Hybrid가 표시될 때까지 기다리세요.

명령줄에서 실행할 때에는 이 폴더에서 다음 중 한 줄을 사용합니다. 브라우저가 자동으로 열리지 않으면 http://127.0.0.1:8787 를 여세요.

```bash
python start.py
python start.py --hybrid
```

설치만 하려면 시작 명령 뒤에 --prepare-only, 패키지를 재점검하려면 --repair를 추가합니다. 이 PC에 python 대신 py만 등록되어 있다면 py -3.12 또는 py -3.13으로 시작하세요.

## 90초 시연 순서

1. Hybrid에서 ‘쉬고 싶은 날’을 골라 한 곡을 검색합니다. 단계별 소요 시간, 후보 수와 어떤 검색 경로가 고른 곡인지 확인합니다. 모델 점수는 추천 확률로 표시하지 않습니다.
2. 부하 테스트에서 ‘6건 동시 요청’을 누릅니다. 예시 일기만 전송됩니다. 추론 1건, 대기 2건과 초과 요청 응답을 설명합니다. 접수 수는 처리 속도에 따라 달라집니다.
3. 대기 중에 한 곡 찾기로 돌아가 다른 예시를 고르고 ‘키워드로 빠르게 찾기’를 누릅니다. 별도 BM25 경로가 동작합니다. 자동으로 추천 모델을 바꾸지 않습니다.
4. 부하 테스트로 돌아가 대기 순서가 줄어드는지 봅니다. 브라우저의 요청 목록과 서버 전체 누계를 구분합니다. 화면을 새로 고치면 브라우저 목록은 초기화됩니다. 모든 추론이 끝나는 시간은 PC 성능에 따라 90초보다 길 수 있습니다.

## 서버 구조와 한계

- 단일 Uvicorn 프로세스가 요청을 접수하고 한 개의 자식 프로세스가 무거운 모델을 한 번 로딩합니다. 가중치·인덱스 SHA-256과 차원, 정규화, 모델 리비전을 확인하고 짧은 입력으로 예열합니다. E5 입력은 384토큰 조각으로 나누고 가중 평균합니다. KURE는 4쌍씩 최대 512토큰으로 채점합니다. 동점은 가사 그룹 ID 순으로 결정합니다.
- 대기열은 메모리 기반 선입선출입니다. 대기 시간을 초과한 작업은 expired로 종료합니다. 실행 시간 초과 또는 워커 장애가 발생하면 해당 요청을 실패로 처리하고 워커를 교체합니다. 실패한 일기를 자동 재실행하지 않습니다. 연속 3회 실패 시 기본 경로를 offline으로 중단합니다. 원인을 해결하고 서버를 다시 시작합니다. 서버 전체가 종료되면 처리 중이던 작업과 대기열은 복원되지 않습니다.
- 빠른 검색은 Hybrid 모드에서 독립적인 메모리 인덱스와 스레드를 사용합니다. 2건 동시 실행, 분당 60건 접수로 제한합니다. 무거운 모델과 인덱스 내용은 같지만 검색 방식이 다릅니다. 키워드가 전혀 겹치지 않으면 임의의 곡을 고르지 않습니다. 기존 개발 102편에서 BM25 단독 35편, Hybrid 56편이 적합했습니다. 부하 테스트의 합성 일기는 별도 채점하지 않았습니다.
- 일기 원문을 서버 파일 또는 기본 접근 로그에 기록하지 않습니다. 처리 요청에는 최대 2,000자, 본문에는 최대 16KiB를 허용합니다. 작업 ID를 아는 사람이 결과를 볼 수 있습니다. ID는 공유하지 마세요. 결과는 기본 300초 보관 후 삭제하며, 브라우저에 보이는 결과는 직접 지우거나 창을 닫아 주세요. 반환 데이터에는 가사와 일기 원문이 없습니다.
- 접수 제어는 프로세스 단위입니다. 인증이나 IP별 할당량, 외부 대기열, TLS, 다중 노드 조정은 없습니다. 단일 사용자 로컬 시연용으로만 실행하세요. 포트 공개, 리버스 프록시를 통한 외부 노출, 여러 Uvicorn 워커 사용은 고려하지 않았습니다. 공개 운영 전에는 인입 인증·데이터 권리·개인정보 처리·작업 소유권·로그 마스킹·공유 큐·목표 GPU 용량과 비용을 검증해야 합니다.

## API

| 경로 | 동작 |
|---|---|
| POST /jobs | JSON 본문 {"diary":"오늘은 작은 성취가 기쁘다."}으로 접수하고 202와 job ID 반환 |
| GET /jobs/{job} | queued, running, done, expired, failed, timeout과 대기·실행 시간 조회 |
| DELETE /jobs/{job} | 대기 취소 또는 보관 결과 삭제. 실행 중이면 409 |
| POST /quick | Hybrid에서 사용자가 명시적으로 고른 BM25 동기 검색. 동일한 JSON 형식 |
| GET /health/live, /health/ready | API 생존 여부와 모델 준비 완료 여부 분리 |
| GET /stats, /metrics | JSON 현황과 Prometheus 텍스트 형식 지표 |
| GET /openapi.json | FastAPI의 기계 판독용 API 정의 |

입력 오류는 422, 본문 초과는 413, 기본 큐 포화와 준비 중에는 503, 접수 속도 초과에는 429를 돌려줍니다. Retry-After는 재시도 시점의 참고값이며 자리를 예약하지 않습니다. 지표의 p50·p95는 최근 기본 경로 성공 최대 100건의 워커 실행 시간입니다. 대기·네트워크·빠른 검색 시간을 제외하며 표본이 적을 때 운영 성능을 추정하지 않습니다.

기본 설정은 FEEL_QUEUE=2, FEEL_RATE=30, FEEL_WAIT=240, FEEL_TIMEOUT=120, FEEL_BOOT=300, FEEL_TTL=300, FEEL_QUICK_RATE=60, FEEL_THREADS=4입니다. 시간 단위는 초, RATE는 서버 전체 60초 이동창입니다. 이 값은 시연용 정책입니다. CPU가 느리면 FEEL_TIMEOUT과 FEEL_WAIT를 함께 늘리세요. 포트는 FEEL_PORT로 바꿀 수 있습니다.

## 재검증

가상환경 Python을 사용합니다. Windows의 경우 아래 python 대신 .feelody\Scripts\python.exe, Linux에서는 .feelody/bin/python을 사용하세요. 부하 스크립트는 별도 임시 포트에 자체 서버를 띄웁니다. 기존 서버를 종료해 모델 메모리 중복을 피하세요.

```bash
python -m unittest discover -s tests -v
python tests/burst.py
python tests/burst.py --hybrid
python prepare.py --hybrid --check
```

모델 없이 API 정책만 검토할 경우 python -m pip install -r requirements.txt 후 첫 명령을 사용합니다. tests/test_app.py는 모델 대역으로 한도 초과, 강제 종료, 시간 만료, 대기 취소, 실패 반복과 재시작을 점검합니다. tests/burst.py는 실제 계산을 수행하고 reports에 같은 이름의 보고서를 다시 씁니다. 원본을 보관하려면 복사본에서 실행하세요.

## 컨테이너 준비

로컬 CPU에서 먼저 python start.py --hybrid --prepare-only 를 실행해 private/feelody_live_model_kit.zip과 modelcache를 준비합니다. 인덱스와 모델 디렉터리는 컨테이너에 읽기 전용으로 연결합니다. 이미지에 포함하지 않습니다. 코드 검토용 ZIP에는 이 인덱스가 없으므로 개인용 묶음의 private 폴더를 별도로 사용합니다. 비공개 자료를 Git에 올리지 마세요.

```bash
docker compose config -q
docker compose up --build
docker compose down
docker compose -f compose.yaml -f compose.gpu.yaml config -q
docker compose -f compose.yaml -f compose.gpu.yaml up --build
docker compose -f compose.yaml -f compose.gpu.yaml down
```

위 명령은 순서대로 CPU 구성과 선택적 단일 NVIDIA GPU 구성을 보여 줍니다. 실제 Docker 빌드, CUDA 실행, 클라우드 배포는 수행하지 않았습니다. GPU 구성은 PyTorch 2.9.0 cu128과 GPU 한 장을 요청합니다. CUDA를 사용할 수 없으면 자동으로 CPU로 전환하지 않습니다.

참고 문서
- https://pytorch.org/get-started/previous-versions/
- https://docs.docker.com/compose/how-tos/gpu-support/
- https://github.com/sihyeonseo/feelody-recommender/tree/main/research/korean-hybrid
