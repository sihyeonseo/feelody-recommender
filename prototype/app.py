"""
feelody · 백엔드 API
─────────────────────────────────────────────────────────────
일기를 받아서 감성적으로 닮은 K-pop 가사를 추천한다.

모델(KURE-v1) 로딩과 2,600여 곡 임베딩 빌드는 무겁기 때문에,
서버는 즉시 뜨고 백그라운드 스레드에서 추천기를 준비한다.
프런트엔드는 /api/status 를 폴링해서 준비 상태를 확인한다.

실행:
    uvicorn app:app --reload --port 8000
"""

import os
import threading
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from diary2song import SongRecommender

STATIC_DIR = Path(__file__).parent / "static"

# ── 추천기 상태 (백그라운드 로딩) ─────────────────────────────
_recommender: SongRecommender | None = None
_state = {"status": "loading", "song_count": 0, "error": None}
_lock = threading.Lock()


def _warmup():
    """무거운 모델/임베딩을 백그라운드에서 준비한다."""
    global _recommender
    try:
        # 환경변수로 곡 수/시퀀스 길이를 조절할 수 있다(저사양·데모용).
        #   FEELODY_MAX_SONGS=300  FEELODY_MAX_SEQ=128
        max_songs = os.getenv("FEELODY_MAX_SONGS")
        max_seq = os.getenv("FEELODY_MAX_SEQ")
        kwargs = {}
        if max_songs:
            kwargs["max_songs"] = int(max_songs)
        if max_seq:
            kwargs["max_seq_length"] = int(max_seq)
        rec = SongRecommender(**kwargs)
        with _lock:
            _recommender = rec
            _state["status"] = "ready"
            _state["song_count"] = int(len(rec.df))
        print(f"[feelody] 준비 완료 · {_state['song_count']}곡")
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        with _lock:
            _state["status"] = "error"
            _state["error"] = str(exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 서버 기동과 동시에 백그라운드에서 모델/임베딩을 준비한다.
    threading.Thread(target=_warmup, daemon=True).start()
    yield


app = FastAPI(title="feelody", description="당신의 하루와 닮은 노래", lifespan=lifespan)


# ── 요청/응답 스키마 ─────────────────────────────────────────
class RecommendRequest(BaseModel):
    diary: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(5, ge=1, le=20)


@app.get("/api/status")
def status():
    with _lock:
        return dict(_state)


@app.post("/api/recommend")
def recommend(req: RecommendRequest):
    with _lock:
        rec = _recommender
        st = _state["status"]

    if st == "error":
        raise HTTPException(503, "추천 엔진을 불러오지 못했어요. 잠시 후 다시 시도해 주세요.")
    if rec is None:
        raise HTTPException(503, "추천 엔진을 준비하는 중이에요. 잠시만 기다려 주세요.")

    diary = req.diary.strip()
    if not diary:
        raise HTTPException(400, "일기를 입력해 주세요.")

    results = rec.recommend(diary, top_k=req.top_k)
    return {"diary": diary, "results": results}


# ── 정적 파일 (프런트엔드) ───────────────────────────────────
@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/", StaticFiles(directory=STATIC_DIR), name="static")
