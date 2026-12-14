"""공개한 점수표만으로 README의 표를 다시 계산한다. Python 표준 라이브러리만 쓴다.

  python research/llm-reranking/verify.py
"""
import csv, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def mean(x):
    x = list(x)
    return sum(x) / len(x)


def ci(x, n=4000):
    """일기 단위 부트스트랩 95% 구간."""
    rng = random.Random(0)
    b = sorted(mean(rng.choices(x, k=len(x))) for _ in range(n))
    return b[int(n * .025)], b[int(n * .975)]


def qwk(pairs, k=4):
    n = len(pairs)
    a, b = [[sum(p[i] == s for p in pairs) for s in range(k)] for i in (0, 1)]
    seen = sum((x - y) ** 2 for x, y in pairs)
    chance = sum(a[i] * b[j] * (i - j) ** 2 for i in range(k) for j in range(k)) / n
    return 1 - seen / chance


def rankings(path):
    with path.open(encoding="utf-8") as f:
        return {r["diary_id"]: r["ranking"] for r in map(json.loads, f)}


def main():
    truth = {(r["diary_id"], r["lyric_group_id"]): int(r["score"]) for r in read("eval/scores.csv")}
    diaries = sorted({d for d, _ in truth})
    files = sorted((HERE / "runs").glob("*.jsonl")) + sorted((HERE / "runs/exp02").glob("*.jsonl"))
    runs = {path.stem: rankings(path) for path in files}
    common = [d for d in diaries if all((d, r[d][0]) in truth for r in runs.values())]
    print(f"채점된 일기 {len(diaries)}편, (일기, 곡) {len(truth)}쌍")
    print(f"\n[1] 검색 방식별 1위 적합률 P@1 (모든 방식의 1위가 채점된 {len(common)}편)")
    top1 = {}
    for name, run in runs.items():
        top1[name] = {d: float(truth[d, run[d][0]] >= 2) for d in common}
        x = list(top1[name].values())
        lo, hi = ci(x)
        print(f"  {name:18s} {int(sum(x)):3d}/{len(x)}  {mean(x):.3f} [{lo:.3f}, {hi:.3f}]")

    spec = json.loads((HERE / "eval/pilot_llm/spec.json").read_text(encoding="utf-8"))
    pred = {}
    for r in read("eval/pilot_llm/scores.csv"):
        pred.setdefault(r["tag"], {}).setdefault(r["diary_id"], {})[r["lyric_group_id"]] = int(r["score"])
    total = sum(map(len, spec.values()))
    print(f"\n[2] LLM 고르기 시험: dev 일기 {len(spec)}편, {total}쌍")
    print("  무작위 선택 {:.3f}, 가장 좋은 곡만 고를 때 {:.3f}".format(
        mean(mean(truth[d, g] >= 2 for _, g in v) for d, v in spec.items()),
        mean(max(truth[d, g] for _, g in v) >= 2 for d, v in spec.items())))
    pick = {}
    for m in read("eval/pilot_llm/models.csv"):
        tag = m["tag"]
        if tag not in pred:
            print(f"  {tag:24s} 제외 ({m['status']})")
            continue
        pick[tag] = {}
        for d, s in pred[tag].items():
            best = max(s.values())  # LLM이 가장 높게 준 곡. 동점이면 평균
            pick[tag][d] = mean(truth[d, g] >= 2 for g, v in s.items() if v == best)
        pairs = [(truth[d, g], v) for d, s in pred[tag].items() for g, v in s.items()]
        missing = sum(len(spec[d]) - len(pred[tag].get(d, {})) for d in spec) if m["diaries"] == "40" else \
            sum(len(spec[d]) - len(s) for d, s in pred[tag].items())
        x = list(pick[tag].values())
        lo, hi = ci(x)
        print(f"  {tag:24s} 적중률 {mean(x):.3f} [{lo:.3f}, {hi:.3f}]  QWK {qwk(pairs):6.3f}  누락 {missing:3d}  "
              f"일기 {len(x)}편  {m['mean_latency_s']}초")

    print("\n[3] 같은 일기끼리 짝지은 차이")
    g = pick["gemma4-12b-nothink"]
    others = [(t, pick[t]) for t in ("gemma4-12b-think", "qwen3.5-9b-think", "gemini-3.5-flash_pack7")]
    others += [("검색 " + t, top1[t]) for t in ("e5_mean", "kure_mean_csls")]
    h = [top1["hybrid"][d] - top1["e5"][d] for d in common]
    print("  hybrid - e5 (검색끼리, {}편) {:+.3f} [{:+.3f}, {:+.3f}]".format(len(h), mean(h), *ci(h)))
    for name, o in others:
        ids = [d for d in g if d in o]
        x = [g[d] - o[d] for d in ids]
        lo, hi = ci(x)
        print(f"  Gemma 4 - {name:24s} {mean(x):+.3f} [{lo:+.3f}, {hi:+.3f}]  n={len(ids)}")


if __name__ == "__main__":
    main()
