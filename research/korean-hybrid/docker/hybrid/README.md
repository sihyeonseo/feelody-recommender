# 한국어 Hybrid 한 곡 추천 · 로컬 CPU 실행

`research/korean-hybrid` 디렉터리에서 빌드한다. `feelody_live_model_kit.zip`을 로컬에 풀고 그 안의 `feelody-live/artifacts` 디렉터리를 아래 경로에 지정한다. 이 디렉터리 바로 아래에 `b1_e5_v01/groups.json`과 `modern_large_dev01/manifest.json` 및 행렬 블록이 있어야 한다.

```powershell
docker build -f docker/hybrid/Dockerfile -t feelody-hybrid .
$artifacts = (Resolve-Path ".\feelody-live\artifacts").Path
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
"연말 파티가 끝나고 집에 오니 허전했다." | docker run --rm -i --mount "type=bind,source=$artifacts,target=/artifacts,readonly" -v feelody-models:/models feelody-hybrid
```

첫 실행은 고정 리비전의 E5와 KURE 가중치를 내려받으며 이후에는 Docker 볼륨을 재사용한다. 일기를 표준 입력으로 받고 곡 ID, 곡명, 가수, 가사 그룹 ID를 JSON 한 줄로 출력한다. 이 명령은 일기 한 편마다 모델을 다시 로드한다. 일기와 가사는 이미지에 포함되지 않는다.

E5 상위 30개 가사 그룹과 BM25 1위의 합집합을 KURE로 채점한다. 점수 동률이면 가사 그룹 ID 오름차순을 적용한다. 기존 Colab 평가와의 동등성은 같은 원문과 인덱스로 곡 ID를 대조해 확인한다. CPU 소요 시간과 컨테이너 재현율은 아직 측정하지 않았다.

[평가 설계와 실험 결과](../../docs/korean-hybrid-evaluation.md)
