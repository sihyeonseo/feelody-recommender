"""시스템별 상위 k곡을 일기마다 합쳐(pooling) Gemini 채점 묶음 파일을 만든다.

- 곡 ID는 묶음마다 무작위 코드(S001…)로 바꾸고, 일기 안 후보 순서도 섞는다 → 어느 시스템이 골랐는지 모름.
- 한 묶음 안에서 반복되는 곡의 가사는 한 번만 싣는다.
- 이미 채점된 (일기, 가사그룹) 쌍은 건너뛴다 → 새 시스템이 추가되면 새로 나온 곡만 채점.

사용: python src/make_grading_batches.py --runs runs --systems bm25 e5 e5_kure hybrid --k 3 --per-batch 15 --out eval/batches/r1
"""
import argparse, json, random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_run(path):
    return {r["diary_id"]: r["ranking"] for r in map(json.loads, open(path, encoding="utf-8"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--limit", type=int, default=0, help="일기 수 제한 (파일럿용)")
    ap.add_argument("--per-batch", type=int, default=15)
    ap.add_argument("--graded", type=Path, default=ROOT / "eval/labels.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--ids", type=Path, help="이 파일(한 줄에 일기 ID 하나)에 있는 일기만 사용")
    ap.add_argument("--prefix", default="B", help="묶음 이름 접두어 (다른 실험 묶음과 이름이 겹치지 않게)")
    ap.add_argument("--max-pairs", type=int, default=10**9, help="묶음당 최대 (일기, 곡) 쌍 수")
    a = ap.parse_args()
    rng = random.Random(a.seed)

    groups = {g["lyric_group_id"]: g for g in json.load(open(ROOT / "data/processed/catalog.json", encoding="utf-8"))}
    diaries = pd.read_csv(ROOT / "data/processed/diaries_split.csv").set_index("file_id")
    runs = {s: load_run(a.runs / f"{s}.jsonl") for s in a.systems}
    done = set()
    if a.graded.exists():
        lab = pd.read_csv(a.graded)
        done = set(zip(lab.diary_id, lab.lyric_group_id))

    ids = [d for d in runs[a.systems[0]] if diaries.loc[d, "split"] in a.splits]
    if a.ids:
        keep = set(a.ids.read_text(encoding="utf-8").split())
        ids = [d for d in ids if d in keep]
    ids.sort(key=lambda d: rng.random())
    if a.limit:
        ids = ids[: a.limit]
    pool = {}
    for d in ids:
        cand = []
        for s in a.systems:
            for g in runs[s][d][: a.k]:
                if g not in cand and (d, g) not in done:
                    cand.append(g)
        if cand:
            rng.shuffle(cand)
            pool[d] = cand

    rubric = (ROOT / "eval/rubric.md").read_text(encoding="utf-8")
    a.out.mkdir(parents=True, exist_ok=True)
    # 일기 per_batch편 또는 쌍 max_pairs개 중 먼저 차는 쪽에서 묶음을 끊는다
    chunks, cur = [], []
    for d in pool:
        if cur and (len(cur) >= a.per_batch or sum(len(pool[x]) for x in cur) + len(pool[d]) > a.max_pairs):
            chunks.append(cur); cur = []
        cur.append(d)
    if cur:
        chunks.append(cur)
    mapping = []
    for bi, chunk in enumerate(chunks):
        bid = f"{a.prefix}{bi + 1:03d}"
        songs = sorted({g for d in chunk for g in pool[d]}, key=lambda g: rng.random())
        code = {g: f"S{i + 1:03d}" for i, g in enumerate(songs)}
        lines = [rubric, "", f"# 채점 묶음 {bid}", "",
                 f"일기 {len(chunk)}편, 채점할 (일기, 곡) 쌍 {sum(len(pool[d]) for d in chunk)}개.",
                 "각 일기 바로 아래에 그 일기에서 채점할 곡들의 가사가 붙어 있다. item_id에는 곡 코드(S…)를 쓴다.",
                 "모든 쌍을 빠짐없이 한 줄씩 출력하라.", ""]
        # 곡 가사를 일기마다 바로 아래에 붙인다 (공유 섹션은 곡끼리 근거가 섞이는 환각을 유발했다)
        for d in chunk:
            lines += ["=" * 40, f"## 일기 {d}", diaries.loc[d, "text"], "", f"### 일기 {d}의 채점 대상 곡", ""]
            for g in pool[d]:
                lines += [f"#### [{d}] 곡 {code[g]}", groups[g]["lyrics_text"], ""]
            mapping += [{"batch": bid, "diary_id": d, "item_id": code[g], "lyric_group_id": g} for g in pool[d]]
        (a.out / f"{bid}.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(mapping).to_csv(a.out / "mapping.csv", index=False)
    n = len(mapping)
    print(f"diaries={len(pool)} pairs={n} avg_per_diary={n / max(len(pool), 1):.1f} batches={len(chunks)}")


if __name__ == "__main__":
    main()
