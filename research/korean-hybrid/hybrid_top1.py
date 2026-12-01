"""Run the Korean Hybrid top-one study pipeline on one diary from stdin."""
import json
import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np


def grams(text):
    for word in re.findall(r"[가-힣a-z0-9]+", text.lower()):
        if len(word) == 1:
            yield word
        else:
            yield from (word[i:i + 2] for i in range(len(word) - 1))


class BM25:
    def __init__(self, groups):
        self.postings = defaultdict(list)
        lengths = []
        self.ids = [g["lyric_group_id"] for g in groups]
        for i, group in enumerate(groups):
            counts = Counter(grams(group["lyrics_text"]))
            lengths.append(sum(counts.values()))
            for token, freq in counts.items():
                self.postings[token].append((i, freq))
        self.norm = 1.2 * (0.25 + 0.75 * np.asarray(lengths) / np.mean(lengths))

    def first(self, diary):
        scores = np.zeros(len(self.ids))
        for token in sorted(set(grams(diary))):
            docs = self.postings.get(token, ())
            idf = math.log1p((len(scores) - len(docs) + 0.5) / (len(docs) + 0.5))
            for i, freq in docs:
                scores[i] += idf * freq * 2.2 / (freq + self.norm[i])
        return min(range(len(scores)), key=lambda i: (-scores[i], self.ids[i]))


def recommend(diary, index, lexical):
    from feelody_model_index import select

    pool = index.dense_candidates(diary)
    extra = lexical.first(diary)
    if extra not in pool:
        pool.append(extra)
    candidates = [index.gs[i] for i in pool]
    scores = index.cross_scores(diary, candidates)
    winner = candidates[select(scores, candidates, 1)[0]]
    song = winner["songs"][0]
    return {"song_id": str(song["song_id"]), "title": song["title"],
            "artist": song["artist"], "lyric_group_id": winner["lyric_group_id"]}


def main():
    diary = sys.stdin.read().strip()
    if not diary:
        raise SystemExit("표준 입력으로 일기를 전달하세요.")
    from feelody_model_index import ModelIndex

    index = ModelIndex()
    print(json.dumps(recommend(diary, index, BM25(index.gs)), ensure_ascii=False))


if __name__ == "__main__":
    main()
