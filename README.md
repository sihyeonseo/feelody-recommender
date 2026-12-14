# Feelody

한국어 일기를 읽고 **그날의 감정에 어울리는 K-pop 한 곡**을 고르는 추천 연구다.

지금 답하려는 질문은 하나다. **LLM은 노래를 잘 고르지만 느리고 비싸다. 작은 검색·재순위 모델이 그 품질을 어디까지, 얼마나 싸게 따라잡을 수 있을까?**

## 지금까지의 결과

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="research/llm-reranking/assets/pilot_pick_dark.png">
  <img src="research/llm-reranking/assets/pilot_pick_light.png" alt="dev 일기 40편에서 고른 한 곡이 적합한 비율. Gemma 4 12B 0.76, 생각 켠 Gemma 4 0.69, 생각 켠 Qwen3.5 9B 0.63, E5 검색 0.45, Qwen3 8B 0.45, KURE 검색 0.42, A.X 4.0 Light 0.37. 무작위 0.30, 가장 좋은 곡만 고르면 0.90.">
</picture>

1. **임베딩 모델을 바꾸는 것만으로는 부족했다.** 임베딩 검색 12가지를 일기 374편에서 비교하니 1위 적합률이 0.33~0.42였다.
2. **이미 찾은 노래 중에서 고르는 단계에 개선 여지가 컸다.** 채점이 끝난 후보 5~10곡 중에서 고르게 하자 Gemma 4 12B는 0.76, 같은 일기의 E5 검색 1위는 0.45였다(차이 +0.31, 95% 구간 +0.15~+0.47).
3. **공개 모델로도 충분했다.** 같은 28편에서 Gemma 4 12B와 Gemini 3.5 Flash API의 차이는 +0.03(95% 구간 -0.06~+0.11)으로, 우열을 가릴 수 없었다. Gemma는 무료 Colab T4에서 돌렸다.

위 시험에서 LLM은 **이미 채점된 곡들** 가운데 하나를 골랐다. 전체 2,242곡에서 검색한 후보를 그대로 넘겼을 때의 성능은 아직 측정하지 않았다. 적합 여부는 사람이 아니라 Gemini 웹이 채점했다. [방법, 전체 표, 한계](research/llm-reranking/README.md)

## 다음 단계

- [x] 검색 방식 16가지 비교, 병목 확인
- [x] 재순위와 학습용 점수를 맡길 공개 LLM 선정
- [x] 2,242곡 가사의 감정 요약
- [ ] 감정 요약끼리 비교하는 검색
- [ ] 실제 검색 상위 10곡을 LLM이 다시 정렬
- [ ] LLM이 매긴 점수로 작은 재순위 모델 학습
- [ ] 품질과 비용을 한 그래프로 비교하고 웹 서비스에 적용

## 연구 단계

| 순서 | 연구 | 알아낸 것 | 채점 |
| --- | --- | --- | --- |
| 1 | [초기 검색](research/pre-a1/) | 가사 유사도가 높다고 감정이 맞지는 않았다 | 사람 |
| 2 | [Hybrid 검색](research/korean-hybrid/) | E5 + BM25 + KURE 재순위로 개발 102편 중 50→56편, 보류 28편 중 20→22편 적합 | 사람 |
| 3 | [감정 요약 검색](research/emotion/) | 일기와 가사를 감정으로 요약하자 60편 중 12→21편 적합 (p=0.078) | 사람 |
| 4 | [**LLM 재순위**](research/llm-reranking/) (진행 중) | 위 결과 | Gemini 웹 |

단계마다 일기와 채점자가 달라서 **단계 사이의 숫자는 직접 비교할 수 없다.** 1~2단계의 자세한 기록은 [연구 연혁](docs/history.md)에 있다.

## 폴더

```text
research/
  pre-a1/          1. 초기 검색 실험
  korean-hybrid/   2. Hybrid 검색, 속도 측정, 로컬 FastAPI 시연
  emotion/         3. 감정 요약 검색
  llm-reranking/   4. LLM 재순위 (진행 중)
prototype/         첫 시제품 웹앱 (KURE-v1 임베딩 검색)
docs/history.md    1~2단계 연구 연혁
```

[feelody.shop](https://feelody.shop/)의 웹 데모는 외부 LLM을 쓰는 별도 서비스이며, 이 저장소의 모델은 아직 들어가 있지 않다.

## 결과 검산

모델이나 원문 없이 공개된 점수표로 표의 숫자를 다시 계산한다. Python 3만 있으면 된다.

```bash
python research/llm-reranking/verify.py
python research/emotion/verify.py
python research/pre-a1/verify_reports.py
```

## 데이터와 라이선스

4단계의 일기는 국립국어원 비출판물 말뭉치에서 가져왔고, 1~3단계는 그와 다른 평가용 일기를 썼다. **일기 원문과 가사 전문은 저장소에 넣지 않는다.** 4단계 자료는 문서 ID, 곡 ID, 점수만 공개한다. [MIT 라이선스](LICENSE)는 코드에 적용되며 일기와 가사에는 적용되지 않는다.
