# 한국어 일기 기반 K-pop 추천 연구

E5가 검색한 30개 가사 그룹에 BM25 1위를 추가하고, KURE가 일기와 각 후보의 가사를 함께 입력받아 최종 한 곡을 고른다. 공개 사전학습 가중치를 고정하고 검색 및 재순위 방식을 비교했다.

[블라인드 평가 및 실패 사례](docs/korean-hybrid-evaluation.md) · [로컬 CPU Docker 실행 안내](docker/hybrid/README.md)

모델 키트는 별도로 준비한다. Docker 실행 결과와 Colab 추천 결과의 일치 여부는 미검증이다.
