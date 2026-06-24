"""
diary2song.py
─────────────────────────────────────────────────────────────
일기를 적으면, 가장 의미적으로 닮은 K-pop 가사를 추천해주는 코드.
nlpai-lab/KURE-v1 임베딩으로 일기 ↔ 가사를 cosine 유사도로 비교한다.

웹사이트(FastAPI 등)에서는 SongRecommender를 한 번만 생성해두고
recommend()만 호출하면 된다.

설치:
    pip install sentence-transformers pandas numpy
실행:
    python diary2song.py
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

DATA_PATH = "melon_kpop_lyrics_dataset_2000_2025.csv"
MODEL_NAME = "nlpai-lab/KURE-v1"
CACHE_DIR = Path(".cache")


class SongRecommender:
    def __init__(self, data_path=DATA_PATH, model_name=MODEL_NAME, device=None,
                 max_seq_length=256, max_songs=None):
        # 가사 없는 행은 제외
        self.df = (
            pd.read_csv(data_path)
            .dropna(how="any")
            .reset_index(drop=True)
        )

        # 중복 곡 제거
        self.df.drop_duplicates(subset=["song_id"], inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        # max_songs: 곡 수를 제한한다(저사양/데모 환경에서 빌드 시간 단축용).
        # 차트 순위(Rank)가 높은 곡 위주로 남겨 인지도 높은 곡을 우선한다.
        # None이면 전체 곡을 사용한다.
        if max_songs:
            self.df = (
                self.df.sort_values("Rank")
                .head(int(max_songs))
                .reset_index(drop=True)
            )

        # device=None 이면 sentence-transformers가 자동으로 GPU/CPU 선택
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name

        # 가사를 앞부분 max_seq_length 토큰까지만 사용한다.
        # KURE-v1(BGE-M3 기반)의 기본 최대 길이는 8192라서, 긴 가사를 그대로
        # 넣으면 CPU에서 임베딩 생성이 매우 느려진다. 감정의 핵심은 앞부분에
        # 충분히 담기므로 256 토큰으로 잘라 속도를 크게 끌어올린다.
        # (GPU 머신이라면 None을 넘겨 전체 가사를 써도 된다.)
        self.max_seq_length = max_seq_length
        if max_seq_length:
            self.model.max_seq_length = max_seq_length

        # 같은 이름의 파일이 이미 있으면 mkdir(exist_ok=True)도 터지므로 방어 처리
        if CACHE_DIR.exists() and not CACHE_DIR.is_dir():
            CACHE_DIR.unlink()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.embeddings = self._load_or_build_embeddings()  # (N, dim), L2 정규화됨

    # ── 가사 임베딩: 처음 한 번만 만들고 디스크에 캐싱 ──────────────
    def _cache_key(self):
        # 모델/곡 목록이 바뀌면 캐시가 자동으로 무효화되도록 해시 사용
        h = hashlib.md5()
        h.update(self.model_name.encode())
        h.update(str(self.max_seq_length).encode())
        h.update("".join(self.df["song_id"].astype(str)).encode())
        return h.hexdigest()[:12]

    def _load_or_build_embeddings(self):
        cache_file = CACHE_DIR / f"lyrics_emb_{self._cache_key()}.npy"
        if cache_file.exists():
            print(f"[cache] 임베딩 로드: {cache_file}")
            return np.load(cache_file)

        print(f"[build] {len(self.df)}곡 가사 임베딩 생성 중... (처음 한 번만 시간이 걸려요)")
        emb = self.model.encode(
            self.df["Lyrics"].tolist(),
            batch_size=16,
            normalize_embeddings=True,  # 정규화하면 dot product == cosine 유사도
            show_progress_bar=True,
        )
        emb = np.asarray(emb, dtype=np.float32)
        np.save(cache_file, emb)
        print(f"[cache] 저장 완료: {cache_file}")
        return emb

    # ── 추천: 일기 → top_k 곡 ──────────────────────────────────────
    def recommend(self, diary_text, top_k=5):
        q = self.model.encode([diary_text], normalize_embeddings=True)
        q = np.asarray(q, dtype=np.float32)[0]

        scores = self.embeddings @ q  # (N,) cosine 유사도
        idx = np.argsort(-scores)[:top_k]

        results = []
        for rank, i in enumerate(idx, start=1):
            row = self.df.iloc[i]
            results.append(
                {
                    "rank": rank,
                    "score": float(scores[i]),
                    "song_name": row["Song_Name"],
                    "singer": row["Singer"],
                    "year": int(row["Year"]),
                    "song_id": int(row["song_id"]),
                    "lyrics_preview": str(row["Lyrics"])[:120] + "...",
                }
            )
        return results


if __name__ == "__main__":
    rec = SongRecommender()

    diary = (
        "오늘은 하루종일 비가 왔다. 창밖을 보면서 옛날 생각이 많이 났고, "
        "헤어진 사람이 잘 지내는지 문득 궁금해졌다. 보고 싶지만 연락은 못 하겠다."
    )

    print("\n📔 일기:", diary, "\n")
    print("🎵 추천 곡:")
    for r in rec.recommend(diary, top_k=3):
        print(
            f"  {r['rank']}. {r['song_name']} - {r['singer']} "
            f"({r['year']})  [유사도 {r['score']:.3f}]"
        )
        print(f"     {r['lyrics_preview']}\n")
