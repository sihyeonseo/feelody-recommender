"""Gemini가 출력한 JSON Lines를 mapping.csv와 합쳐 eval/labels.csv에 누적한다.

사용: python src/ingest_labels.py --batch-dir eval/batches/pilot --batch B001 --raw eval/raw/pilot_B001.jsonl [--round r1]
검증: 누락·중복·범위 밖 점수·모르는 item_id를 보고하고, 누락이 있으면 저장하지 않는다(--allow-missing로 허용).
"""
import argparse, json, re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def parse(text):
    rows = []
    for line in text.splitlines():
        line = line.strip().strip(",")
        if not line.startswith("{"):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            m = re.search(r'"diary_id"\s*:\s*"([^"]+)".*?"item_id"\s*:\s*"([^"]+)".*?"score"\s*:\s*(\d)', line)
            if m:
                rows.append({"diary_id": m[1], "item_id": m[2], "score": int(m[3])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-dir", type=Path, required=True)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--round", default="r1", help="같은 쌍을 다시 채점한 경우 구분 (재현성 점검용)")
    ap.add_argument("--judge", default="gemini-web-4-neon")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--labels", type=Path, default=ROOT / "eval/labels.csv")
    a = ap.parse_args()

    mp = pd.read_csv(a.batch_dir / "mapping.csv")
    mp = mp[mp.batch == a.batch]
    got = parse(a.raw.read_text(encoding="utf-8"))
    got["diary_id"] = got["diary_id"].astype(str).str.replace("일기", "").str.strip()
    m = mp.merge(got, on=["diary_id", "item_id"], how="left", indicator=True)
    dup = got.duplicated(["diary_id", "item_id"]).sum()
    unknown = len(got.merge(mp, on=["diary_id", "item_id"], how="left", indicator=True).query("_merge=='left_only'"))
    missing = m.score.isna().sum()
    bad = (~m.score.dropna().isin([0, 1, 2, 3])).sum()
    print(f"expected={len(mp)} returned={len(got)} missing={missing} duplicate={dup} unknown={unknown} bad_score={bad}")
    if (missing and not a.allow_missing) or bad:
        raise SystemExit("저장하지 않음: 누락 또는 잘못된 점수가 있다.")
    m = m.dropna(subset=["score"]).drop_duplicates(["diary_id", "item_id"])
    m["score"] = m.score.astype(int)
    # evidence(가사 인용)가 실제 그 곡 가사에 있는지 자동 대조 → 환각 탐지
    cat = {g["lyric_group_id"]: re.sub(r"\s+", "", g["lyrics_text"]).lower()
           for g in json.load(open(ROOT / "data/processed/catalog.json", encoding="utf-8"))}
    if "evidence" in m:
        def ok(r):
            ev = re.sub(r"[\s\"'.,…·]+", "", str(r.evidence or "")).lower()
            return bool(ev) and ev in re.sub(r"[\"'.,…·]+", "", cat[r.lyric_group_id])
        m["evidence_ok"] = [ok(r) for r in m.itertuples()]
        print(f"evidence found in lyrics: {m.evidence_ok.sum()}/{len(m)}")
    m["round"], m["judge"] = a.round, a.judge
    m["graded_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cols = ["diary_id", "lyric_group_id", "score", "fatal", "diary_emotion", "diary_emotion_clarity", "evidence",
            "evidence_ok", "reason",
            "batch", "item_id", "round", "judge", "graded_at"]
    m = m.reindex(columns=cols)
    if a.labels.exists():
        old = pd.read_csv(a.labels)
        m = pd.concat([old, m]).drop_duplicates(["diary_id", "lyric_group_id", "round"], keep="last")
    a.labels.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(a.labels, index=False, encoding="utf-8-sig")
    print("labels:", len(m), "| score dist:", m.score.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
