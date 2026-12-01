# FEELoDY Recommender

한국어 일기를 읽고 그날의 감정에 어울리는 K-pop **한 곡**을 고르는 추천 엔진이다. 같은 상황을 묘사해도 화자가 느낀 감정과 그 변화는 다를 수 있다. 이 연구에서는 사람이 일기와 가사를 읽고 감정 적합도를 채점하고, 검색 방법을 바꿨을 때 최종 1곡의 선택이 어떻게 달라지는지 비교했다.

**주요 결과** · 개발 일기 102편에서 기존 방식은 50편, Hybrid는 56편에서 적합한 1위를 골랐다. 보류 28편에서는 20편에서 22편으로 늘었다. [연구 설계와 오류 분석](research/korean-hybrid/docs/korean-hybrid-evaluation.md)

## A1 이전: 무엇을 해 보고 무엇을 바꿨나

A1은 프로젝트의 첫 실험이 아니라 **검색 후보와 최종 추천을 따로 블라인드 평가한 A1–A4 시리즈의 시작**이다. 처음에는 “가장 비슷한 가사가 가장 어울리는 노래인가?”부터 확인했다.

| 시도 | 관찰 | 다음 결정 |
| --- | --- | --- |
| E5-small 직접 검색(B1), 한국어 BGE 비교(B2), 14개 감정 문장과의 유사도 패턴으로 검색(B3) | 고전 일기 10편에서 1위가 사람 점수 2점 이상인 경우는 B1 3편, B3 4편. 반면 현대 일기 114편에서 지정 참고곡이 상위 50개 안에 든 경우는 B1 16편, B3 13편 | 정해 둔 참고곡을 찾는 능력과 실제 추천의 감정 적합도를 별도로 평가했다. B2는 비교 코드가 있지만 이 표에 검증된 성능 수치는 없다. |
| 일기·가사를 감정 문장으로 요약해 검색 | MA_007에서 사람이 3점으로 본 〈그대 내게 묻는다면〉이 비교한 5곡 중 요약 조건에 따라 5위 또는 3위였다. 기다림을 묘사해도 핵심은 돌아온 사람을 맞는 기쁨이었다. | 요약 유사도가 높다는 이유만으로 적합하다고 판단하지 않았다. 이 사례는 개발 중 수기 비교이며 전체 카탈로그의 성능 추정치가 아니다. |
| 검색 후보를 다시 정렬해 3곡 추천 | 50곡 후보 실험 이후 원문 E5-large 상위 30개 → KURE-nano 상위 3개를 비교 기준으로 삼았다. 같은 일기 10편에서 2점 이상 추천은 검색만 사용하면 4/30자리, 재순위화하면 10/30자리였다. | 재순위화를 유지하되 검색이 찾은 적합곡을 밀어내는지도 조사했다. 30개가 최적이라는 비교 결과는 아니다. |
| 가사 추임새의 반복 축약 | 가사 2,242그룹 중 90개가 바뀌었지만, **후보를 고정한** 10편에서는 최종 3곡과 순서가 모두 같았다. | 원문 유지. 전처리 후 전체 인덱스를 재생성해도 영향이 없다는 뜻은 아니다. |
| 여러 일기에 같은 곡이 반복되는 현상 보정 | 300개 후보 자리에서 고유 가사 그룹은 117→200개로 늘었지만, 기존 채점에서 확인된 적합 후보 출현은 20→19회였다. | 다양성은 늘었으나 적합도 개선 근거가 없어 기본 설정에는 넣지 않았다. 미채점 후보는 오답으로 세지 않았다. |

**A1로 이어진 질문:** 039번 일기의 후보 30개를 전부 채점하니 검색 19위와 22위에는 적합곡이 있었지만, 재순위화 뒤 상위 3곡은 모두 0점이었다. 최종 추천만 보면 “검색이 못 찾았다”와 “찾고도 순위에서 밀렸다”를 구별할 수 없다. 이 구분이 아래 A1 후보 진단을 읽는 출발점이다. **초기 10편 파일럿과 A1의 12편 파일럿은 별도 평가**이며, 위 숫자를 A3·A4의 1위 적합률과 이어 붙여 성능 향상률로 계산하지 않는다.

초기 기록: [B1·B2·B3 설계와 블라인드 채점](https://github.com/sihyeonseo/web_feelody/blob/029d0f1bbacb614c075719f2dba74ec9df397839/docs/experiments.md) · [10편 파일럿 집계 및 039번 진단](https://github.com/sihyeonseo/web_feelody/blob/029d0f1bbacb614c075719f2dba74ec9df397839/reports/top3_pilot.json) · [추임새 비교 코드](https://github.com/sihyeonseo/web_feelody/blob/029d0f1bbacb614c075719f2dba74ec9df397839/research/adlib_ablation.py) · [50곡 후보 실험 코드](https://github.com/sihyeonseo/web_feelody/blob/029d0f1bbacb614c075719f2dba74ec9df397839/feelody_rerank_preview.py). 웹 MVP의 [LLM 추천과 30편 비교](https://github.com/sihyeonseo/web_feelody/blob/029d0f1bbacb614c075719f2dba74ec9df397839/README.md)는 후보 카탈로그도 바뀐 별도 서비스 평가다.

## 어떻게 한 곡을 고르는가

1. **의미 검색** · 동일 가사를 묶은 2,242개 그룹에서 multilingual-E5-large가 일기와 가까운 30개를 찾는다.
2. **후보 보완** · 한국어 단어 내부의 문자 bigram으로 BM25 1위를 찾는다. E5 후보와 중복되면 한 번만 센다.
3. **재순위화** · KURE-Reranker-nano가 일기와 후보 가사를 쌍으로 읽어 최대 31개 그룹에 점수를 매긴다. 가장 높은 그룹의 대표곡을 반환한다. 두 신경망 모두 공개된 가중치를 고정해 사용했다.

[Hybrid 구현](research/korean-hybrid/hybrid_top1.py) · [모델 버전·후보 검색·재순위화](research/korean-hybrid/feelody_model_index.py) · [E5 토큰 분할과 임베딩](research/korean-hybrid/feelody_e5.py)

## 무엇을 검증했는가

A 시리즈의 첫 파일럿(A1)에서는 상위 **3곡**을 블라인드 채점해 검색과 재순위화의 실패를 조사했다. 적합한 BM25 1위가 E5 상위 30곡 밖에 있는 사례를 발견해 같은 파일럿(A2)에서 후보 추가를 시험했다. 이후 A3와 A4에서는 **사용자에게 한 곡을 건넬 때 그 곡이 적합한가**를 평가했다. P@1은 1위 곡이 감정 적합도 0~3점 중 2점 이상인 일기의 비율이다.

| 1위 선택 방식 | 개발 102편 (A3) | 보류 28편 (A4) |
| --- | ---: | ---: |
| BM25 | 35/102 (34.3%) | 13/28 (46.4%) |
| E5 상위 30개 → KURE | 50/102 (49.0%) | 20/28 (71.4%) |
| E5 상위 30개 + BM25 1위 → KURE | **56/102 (54.9%)** | **22/28 (78.6%)** |

개발 114편 중 가설을 정한 파일럿 12편을 제외한 102편이 A3의 분모다. 같은 일기에서 기존 방식과 Hybrid를 짝지으면 부적합→적합은 개발 6편, 보류 2편이었고 반대 방향은 각각 0편이었다. 양측 정확 McNemar 검정은 개발 p=0.03125, 보류 p=0.50이었다. 보류 표본에서 달라진 사례가 적어 일반화된 개선 폭에는 불확실성이 크다. [A3 점수표](research/korean-hybrid/evaluation/Feelody_A3_results.csv) · [A4 점수표](research/korean-hybrid/evaluation/Feelody_A4_results.csv)

**실패 사례 D_093** · 좋아하는 선배에게 인사하지 못한 일기에서 〈겁〉이 1위(0점), 〈달팽이와 해바라기〉가 6위(2점)였다. 같은 30곡을 두고 일기를 핵심 문장으로 줄여도 〈겁〉이 1위였다. 이 사례에서는 적합곡을 검색하고도 최종 1위로 선택하지 못했다. [조건별 30곡 순위](research/korean-hybrid/evaluation/Feelody_D093_ABC.csv)

## 코드와 재현 경로

| 목적 | 진입점 | 필요한 입력 |
| --- | --- | --- |
| A1 검색·재순위와 블라인드 평가표 생성 | [A1 Colab 노트북](research/korean-hybrid/notebooks/A1_114.ipynb) · [단계별 채점 도구](research/korean-hybrid/evaluation/Feelody_blind_staged.py) | GPU 런타임, 모델 키트, 평가 일기 CSV |
| A2 후보 추가 효과 확인 | [파일럿 12편의 곡·순위·점수 변화](research/korean-hybrid/evaluation/Feelody_A2_BM25_top1.csv) | 공개 CSV |
| D_093 원문·축약문 비교 | [D_093 Colab 노트북](research/korean-hybrid/notebooks/D093_ABC.ipynb) | 기존 A1 결과 ZIP, 후보진단 채점표 |
| A3 평가표 생성 및 점수 집계 | [A3 Colab 노트북](research/korean-hybrid/notebooks/A3_102.ipynb) | 원 실험의 A1 결과 ZIP, 모델 키트, 일기 CSV. 집계 시 채점 완료 파일 필요 |
| 한 편의 일기를 입력해 한 곡 추천 | [로컬 CPU Docker 실행 안내](research/korean-hybrid/docker/hybrid/README.md) | Docker와 압축 해제한 모델 키트 |

노트북은 기존 Colab 연구 코드를 출력과 세션 메타데이터를 제거해 공개한 것이다. 위 성능표는 기존 블라인드 평가 결과다. CPU Docker 추론과 기존 Colab 결과의 일치 여부는 아직 검증하지 않았다.

## 프로젝트 구분

- 이 저장소의 `research/korean-hybrid/`가 위 평가에 사용한 방법과 결과를 담는다.
- 저장소 루트의 FastAPI 앱은 KURE-v1 임베딩으로 검색하는 초기 프로토타입이다. [초기 앱 실행법과 API](PROTOTYPE.md)
- Cloudflare에서 운영하는 LLM API 기반 웹 MVP는 별도 저장소에 있다. [web_feelody](https://github.com/sihyeonseo/web_feelody)
