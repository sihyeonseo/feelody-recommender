"""0~1점 쌍을 Claude가 재검토하기 쉽게 요약해 출력한다.

1단계(요약): 일기별로 Gemini가 본 핵심 감정, 0~1점 곡의 제목·점수·근거·이유를 한 줄씩 보여준다.
2단계(정밀): --full 로 지정한 (diary_id, lyric_group_id) 쌍은 일기 전문과 가사 전문을 출력한다.

사용:
  python src/review_low.py --round main --batches B001 B002 > eval/review/main_B001-B005.txt
  python src/review_low.py --round main --full WDRW1900101835:abcd1234...
"""
import argparse, json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="main")
    ap.add_argument("--batches", nargs="*")
    ap.add_argument("--full", nargs="*", default=[], help="diary_id:lyric_group_id")
    ap.add_argument("--preview", type=int, default=90, help="일기 앞부분 글자 수")
    a = ap.parse_args()

    cat = {g["lyric_group_id"]: g for g in json.load(open(ROOT / "data/processed/catalog.json", encoding="utf-8"))}
    diaries = pd.read_csv(ROOT / "data/processed/diaries_split.csv").set_index("file_id")
    lab = pd.read_csv(ROOT / "eval/labels.csv")
    lab = lab[lab["round"] == a.round]

    def title(g):
        s = cat[g]["songs"][0]
        return f"{s.get('title', '?')} - {s.get('artist', '?')}"

    if a.full:
        for key in a.full:
            d, g = key.split(":")
            r = lab[(lab.diary_id == d) & (lab.lyric_group_id == g)].iloc[0]
            print("=" * 60, f"\n{d} × {title(g)}  score={r.score} fatal={r.fatal}\nreason: {r.reason}\nevidence: {r.evidence}")
            print("-- 일기 --\n" + diaries.loc[d, "text"])
            print("-- 가사 --\n" + cat[g]["lyrics_text"])
        return

    if a.batches:
        lab = lab[lab.batch.isin(a.batches)]
    for d, grp in lab.groupby("diary_id", sort=False):
        low = grp[grp.score <= 1]
        if low.empty:
            continue
        hi = grp[grp.score >= 2]
        print(f"\n## {d} | 감정: {grp.diary_emotion.iloc[0]} ({grp.diary_emotion_clarity.iloc[0]}) | 일기 앞부분: {diaries.loc[d, 'text'][:a.preview]!r}")
        for r in hi.itertuples():
            print(f"   [{r.score}] {title(r.lyric_group_id)} — {r.reason}")
        for r in low.itertuples():
            f = " FATAL" if str(r.fatal) == "True" else ""
            print(f"   [{r.score}{f}] {r.lyric_group_id} {title(r.lyric_group_id)} — {r.reason} | \"{r.evidence}\"")


if __name__ == "__main__":
    main()
