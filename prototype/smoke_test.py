"""파이프라인 검증용 스모크 테스트 (32곡 부분집합 · 짧은 seq).
전체 빌드는 CPU에서 오래 걸리므로, 로직만 빠르게 확인한다."""
import diary2song as d
import pandas as pd

# 32곡만, 매우 짧은 시퀀스로 빠르게
orig = pd.read_csv
d.pd.read_csv = lambda *a, **k: orig(*a, **k).head(40)
d.CACHE_DIR = d.Path(".cache_smoke")

rec = d.SongRecommender(max_seq_length=64)
print(f"\n곡 수: {len(rec.df)} · 임베딩 shape: {rec.embeddings.shape}")

diary = ("오늘은 하루종일 비가 왔다. 창밖을 보면서 옛날 생각이 많이 났고, "
         "헤어진 사람이 잘 지내는지 문득 궁금해졌다. 보고 싶지만 연락은 못 하겠다.")
print("\n📔 일기:", diary)
print("🎵 추천:")
for r in rec.recommend(diary, top_k=3):
    assert set(r) >= {"rank", "score", "song_name", "singer", "year", "song_id", "lyrics_preview"}
    print(f"  {r['rank']}. {r['song_name']} - {r['singer']} ({r['year']})  [유사도 {r['score']:.3f}]")
print("\nOK: 파이프라인 정상 동작")
