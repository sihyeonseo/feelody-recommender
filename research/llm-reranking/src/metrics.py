"""채점 결과(eval/labels.csv)로 시스템별 지표를 계산한다.

지표 (모두 일기 단위 평균, 95% 부트스트랩 신뢰구간)
  P@1      : 1위 곡 점수 >= 2 인 일기 비율 (주지표)
  mean@1   : 1위 곡 평균 점수 (0~3)
  fatal@1  : 1위 곡 점수 0 인 비율 (치명적 오답)
  nDCG@3   : 상위 3곡의 등급 점수 기반 nDCG (이상적 순위는 채점된 풀 기준)
  judged@k : 상위 k곡 중 채점된 비율 (낮으면 지표를 믿기 어려움)
두 시스템 비교: 같은 일기 짝 부트스트랩으로 P@1 차이의 신뢰구간.

사용: python src/metrics.py --systems bm25 e5 e5_kure hybrid --splits dev [--compare e5_kure hybrid]
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def boot(x, n=5000, seed=0):
    x = np.asarray(x, float)
    r = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return x.mean(), *np.percentile(x[r].mean(1), [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--round", default="main")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()

    lab = pd.read_csv(ROOT / "eval/labels.csv")
    lab = lab[lab["round"] == a.round]
    adj_path = ROOT / "eval/adjudications.csv"  # 0~1점 재검토(Claude) 결과가 있으면 최종 점수로 덮어쓴다
    if adj_path.exists():
        adj = pd.read_csv(adj_path)
        if "round" in adj:
            adj = adj[adj["round"] == a.round]
        adj = adj.set_index(["diary_id", "lyric_group_id"])["final_score"]
        key = list(zip(lab.diary_id, lab.lyric_group_id))
        lab = lab.assign(score=[int(adj.get(k, s)) for k, s in zip(key, lab.score)])
    S = {(r.diary_id, r.lyric_group_id): r.score for r in lab.itertuples()}
    split = pd.read_csv(ROOT / "data/processed/diaries_split.csv").set_index("file_id")["split"]
    runs = {s: {r["diary_id"]: r["ranking"] for r in map(json.loads, open(ROOT / f"runs/{s}.jsonl", encoding="utf-8"))}
            for s in a.systems}
    # 1위가 채점된 일기만 사용 (모든 시스템 공통 집합으로 맞춰 공정 비교)
    ids = [d for d in runs[a.systems[0]] if split[d] in a.splits
           and all((d, runs[s][d][0]) in S for s in a.systems)]
    pool = lab.groupby("diary_id").score.apply(lambda x: sorted(x, reverse=True)).to_dict()
    disc = 1 / np.log2(np.arange(2, 5))

    rows, per = [], {}
    for s in a.systems:
        top1 = np.array([S[(d, runs[s][d][0])] for d in ids])
        nd, judged = [], []
        for d in ids:
            g = [S.get((d, x)) for x in runs[s][d][:3]]
            judged.append(np.mean([v is not None for v in g]))
            gain = np.array([(2 ** (v or 0) - 1) for v in g])
            ideal = np.array([(2 ** v - 1) for v in pool[d][:3]] + [0] * (3 - len(pool[d][:3])))
            nd.append((gain * disc).sum() / max((ideal * disc).sum(), 1e-9))
        per[s] = (top1 >= 2).astype(float)
        p, lo, hi = boot(per[s])
        rows.append({"system": s, "n": len(ids), "P@1": f"{p:.3f} [{lo:.3f}, {hi:.3f}]",
                     "mean@1": round(top1.mean(), 3), "fatal@1": round((top1 == 0).mean(), 3),
                     "nDCG@3": round(float(np.mean(nd)), 3), "judged@3": round(float(np.mean(judged)), 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    if a.compare:
        x, y = per[a.compare[0]], per[a.compare[1]]
        d, lo, hi = boot(y - x)
        print(f"\nP@1 {a.compare[1]} - {a.compare[0]} = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
              f"(win {int(((y == 1) & (x == 0)).sum())} / loss {int(((y == 0) & (x == 1)).sum())})")


if __name__ == "__main__":
    main()
