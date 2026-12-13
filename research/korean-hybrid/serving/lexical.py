"""Character bigram BM25, following the Feelody research pipeline."""
import math
import re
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
        if not np.any(scores): return None
        return min(range(len(scores)), key=lambda i: (-scores[i], self.ids[i]))
