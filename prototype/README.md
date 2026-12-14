# 🎧 feelody — 오늘의 마음과 닮은 노래

> 프로젝트의 첫 시제품이다. 이후 연구와 평가 결과는 [저장소 첫 화면](../README.md)에서 볼 수 있다.

일기를 적으면, `nlpai-lab/KURE-v1` 임베딩으로 **일기 ↔ K-pop 가사**를
cosine 유사도로 비교해 가장 감성이 닮은 노래를 추천해주는 웹앱입니다.

- **데이터**: `melon_kpop_lyrics_dataset_2000_2025.csv` (2000~2025 멜론 차트). 가사 저작권 때문에 저장소에 넣지 않는다. 가지고 있는 파일을 이 폴더에 두고 실행한다.
- **백엔드**: FastAPI (`app.py`) — 모델/임베딩은 백그라운드에서 1회 준비
- **추천 엔진**: `diary2song.py` 의 `SongRecommender`
- **프런트엔드**: `static/` (정적 HTML/CSS/JS, 빌드 불필요)

## 빠른 실행

```bash
cd prototype
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

브라우저에서 <http://localhost:8000> 접속.

> 처음 실행 시 KURE-v1 모델 다운로드(~2GB) + 약 2,200곡 임베딩 빌드가 진행됩니다.
> 이후에는 `.cache/` 의 임베딩을 재사용해 즉시 준비됩니다.
> 그 동안에도 페이지는 열리며, 상단 배지가 **"준비 완료"** 로 바뀌면 추천이 가능합니다.

### ⚡ 성능 메모

- KURE-v1은 BGE-M3 기반의 큰 모델이라 **GPU에서 훨씬 빠릅니다.** GPU 머신이라면
  최초 임베딩 빌드가 수십 초~수 분이면 끝납니다.
- **CPU만 있는 경우** 가사가 길어 빌드가 매우 느려질 수 있어, 기본적으로 가사를
  앞 256토큰까지만 사용하도록 잘랐습니다(`SongRecommender(max_seq_length=256)`).
  더 빠르게 하려면 값을 줄이고(`128`), 품질을 최대로 하려면 `None`(전체 가사)으로 두세요.
- 임베딩은 모델·곡 목록·`max_seq_length` 조합으로 해시 캐싱되므로, **빌드는 단 한 번**만
  일어나고 재시작 시 즉시 로드됩니다.

### 빠른 동작 확인 (전체 빌드 없이)

```bash
python smoke_test.py   # 40곡 부분집합으로 파이프라인만 빠르게 검증
```

## API

| 메서드 | 경로 | 설명 |
| --- | --- | --- |
| `GET` | `/api/status` | 엔진 준비 상태 (`loading` / `ready` / `error`) |
| `POST` | `/api/recommend` | `{ "diary": "...", "top_k": 5 }` → 추천 결과 |

```bash
curl -X POST localhost:8000/api/recommend \
  -H 'Content-Type: application/json' \
  -d '{"diary":"오늘은 하루종일 비가 왔다...", "top_k": 3}'
```

## CLI 테스트

```bash
python diary2song.py
```
