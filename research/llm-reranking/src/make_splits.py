"""일기 평가셋 분할. 같은 작성자의 글이 학습/평가에 동시에 들어가지 않도록 작성자 단위로 나눈다."""
import sys, hashlib
import pandas as pd

d = pd.read_csv(sys.argv[1])
d = d[(d.occupation != "초등학생") & d.n_chars.between(150, 2500)].copy()
# 작성자 ID 해시로 결정적 분할: test 15%, dev 15%, train 70%
h = d.author_id.map(lambda a: int(hashlib.sha256(f"feelody:{a}".encode()).hexdigest(), 16) % 100)
d["split"] = pd.cut(h, [-1, 14, 29, 99], labels=["test", "dev", "train"]).astype(str)
d = d.drop(columns=["title"])  # 제목에 개인 정보가 섞일 수 있어 제외
d.to_csv(sys.argv[2], index=False, encoding="utf-8-sig")
print(d.groupby("split").agg(diaries=("file_id", "size"), authors=("author_id", "nunique"), med_chars=("n_chars", "median")))
print(pd.crosstab(d.occupation, d.split))
