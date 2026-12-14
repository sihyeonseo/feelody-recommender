"""예비 시험 결과를 같은 일기끼리 짝지어 비교한다(일기 단위 부트스트랩). 검색 모델 1위 곡도 같은 일기에서 함께 본다."""
import argparse, json
import numpy as np
import judge_pilot as J


def load(tag):
    return {r["diary_id"]: r["text"] for r in map(json.loads, open(J.PILOT / f"out_{tag}.jsonl", encoding="utf-8"))}


def per_diary(res, spec, lab):
    """일기별 (고른 곡 적중률, [(정답, 예측)...]). 한 곡이라도 빠진 일기는 제외한다."""
    out = {}
    for d, text in res.items():
        got = {x.get("item_id"): int(x["score"]) for x in J.parse_lines(text) if str(x.get("score")) in "0123"}
        pr = [(int(lab[(d, g)]), got[c]) for c, g in spec[d] if c in got]
        if len(pr) == len(spec[d]):
            best = max(p for _, p in pr)
            out[d] = (np.mean([t >= 2 for t, p in pr if p == best]), pr)
    return out


def ci(x, seed=0):
    x = np.asarray(x, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (10000, len(x)))].mean(1)
    return f"{x.mean():+.3f} [{np.quantile(b, .025):+.3f}, {np.quantile(b, .975):+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("others", nargs="+")
    a = ap.parse_args()
    spec = json.loads((J.PILOT / "spec.json").read_text(encoding="utf-8"))
    lab = J.final_labels().set_index(["diary_id", "lyric_group_id"])["score"].to_dict()
    A = per_diary(load(a.base), spec, lab)
    print(f"{a.base}: 일기 {len(A)}편, 적중률 {np.mean([v[0] for v in A.values()]):.3f}")
    for o in a.others:
        B = per_diary(load(o), spec, lab)
        ids = sorted(set(A) & set(B))
        if not ids:
            print(f"{o}: 비교할 일기 없음"); continue
        q = lambda M: J.qwk(*zip(*[p for d in ids for p in M[d][1]]))
        print(f"  vs {o:26s} n={len(ids):2d}  적중률 {np.mean([A[d][0] for d in ids]):.3f} / {np.mean([B[d][0] for d in ids]):.3f}"
              f"  차이 {ci([A[d][0] - B[d][0] for d in ids])}  QWK {q(A):.3f} / {q(B):.3f}")
    for run in sorted((J.ROOT / "runs/exp02").glob("*.jsonl")):
        top = {}
        for r in map(json.loads, run.open(encoding="utf-8")):
            top[r.get("diary_id") or r.get("query_id")] = r
        hit = {}
        for d in A:
            if d in top:
                r = top[d]; items = r.get("ranking") or r.get("results") or r.get("top")
                g = items[0]; g = g if isinstance(g, str) else (g.get("lyric_group_id") if isinstance(g, dict) else g[0])
                if (d, g) in lab:
                    hit[d] = lab[(d, g)] >= 2
        if hit:
            print(f"  vs 검색 {run.stem:18s} n={len(hit):2d}  검색 1위 {np.mean(list(hit.values())):.3f}  차이 {ci([A[d][0] - hit[d] for d in hit])}")


if __name__ == "__main__":
    main()
