"""멜론 가사 CSV → 가사 그룹 카탈로그. 기존 연구와 동일 기준: 곡 ID 중복 제거, 가사 누락 제외, 동일 가사 묶기."""
import sys, json, hashlib, re
import pandas as pd

df = pd.read_csv(sys.argv[1])
df = df.drop_duplicates("song_id")
df = df[df.Lyrics.notna() & (df.Lyrics.str.strip() != "")]
df["norm"] = df.Lyrics.map(lambda s: re.sub(r"\s+", " ", s).strip())
groups = []
for norm, g in df.sort_values(["Year", "Rank"]).groupby("norm", sort=False):
    gid = hashlib.sha256(norm.encode()).hexdigest()[:16]
    groups.append({
        "lyric_group_id": gid, "lyrics_text": norm,
        "songs": [{"song_id": str(r.song_id), "title": r.Song_Name, "artist": r.Singer, "year": int(r.Year), "rank": int(r.Rank)}
                  for r in g.itertuples()],
    })
groups.sort(key=lambda g: g["lyric_group_id"])
json.dump(groups, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print("songs", len(df), "groups", len(groups))
