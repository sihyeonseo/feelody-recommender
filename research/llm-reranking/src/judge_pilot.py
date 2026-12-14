"""C·D 단계용 LLM 고르기 예비 실험.

이미 Gemini 웹(평가 채점자)이 채점한 dev 일기를 후보 LLM에게 같은 기준(rubric v2)으로 다시 채점시키고,
정답지와 얼마나 일치하는지 비교한다. 새로 사람이·웹으로 채점할 필요가 없다.

  spec    : 예비 실험 일기·곡 목록(ID만, 원문 없음) → eval/pilot_llm/spec.json
  gemini  : Gemini API로 채점 (GEMINI_API_KEY)     → eval/pilot_llm/out_<model>.jsonl
  score   : 정답지와 비교                            → 표 출력

Colab(Qwen 등)에서는 이 파일을 그대로 올려 build_prompts()로 같은 프롬프트를 만든다.
"""
import argparse, json, os, random, re, sys, time, urllib.request, urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "eval/pilot_llm"
API = "https://generativelanguage.googleapis.com/v1beta"


def build_prompts(spec, diaries, catalog, rubric):
    """spec: {diary_id: [[code, lyric_group_id], ...]}, diaries: {id: text}, catalog: {gid: lyrics}.
    채점 묶음(make_grading_batches.py)과 같은 형식을 일기 한 편 단위로 만든다."""
    out = []
    for d, items in spec.items():
        lines = [rubric.rstrip(), "", "", f"# 채점 묶음 P-{d}", "",
                 f"일기 1편, 채점할 (일기, 곡) 쌍 {len(items)}개.",
                 "일기 바로 아래에 그 일기에서 채점할 곡들의 가사가 붙어 있다. item_id에는 곡 코드(S…)를 쓴다.",
                 "모든 쌍을 빠짐없이 한 줄씩 출력하라.", "", "=" * 40, f"## 일기 {d}", diaries[d].strip(), "",
                 f"### 일기 {d}의 채점 대상 곡", ""]
        for code, g in items:
            lines += [f"#### [{d}] 곡 {code}", catalog[g], ""]
        out.append({"diary_id": d, "prompt": "\n".join(lines)})
    return out


def build_packed(spec, diaries, catalog, rubric, n):
    """일기 n편을 요청 하나로 묶는다(무료 한도가 요청 횟수 기준이라서). 일기별 블록은 1편짜리와 같다."""
    ids, out = list(spec), []
    for s in range(0, len(ids), n):
        chunk = ids[s:s + n]
        pairs = sum(len(spec[d]) for d in chunk)
        lines = [rubric.rstrip(), "", "", f"# 채점 묶음 K{s // n + 1:03d}", "",
                 f"일기 {len(chunk)}편, 채점할 (일기, 곡) 쌍 {pairs}개.",
                 "각 일기 바로 아래에 그 일기에서 채점할 곡들의 가사가 붙어 있다. item_id에는 곡 코드(S…)를 쓴다.",
                 "곡 코드는 일기마다 새로 시작하므로 diary_id를 반드시 정확히 적는다.",
                 "모든 쌍을 빠짐없이 한 줄씩 출력하라.", ""]
        for d in chunk:
            lines += ["=" * 40, f"## 일기 {d}", diaries[d].strip(), "", f"### 일기 {d}의 채점 대상 곡", ""]
            for code, g in spec[d]:
                lines += [f"#### [{d}] 곡 {code}", catalog[g], ""]
        out.append({"ids": chunk, "prompt": "\n".join(lines)})
    return out


def parse_lines(text):
    rows = []
    for line in text.splitlines():
        line = line.strip().strip(",")
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                m = re.search(r'"item_id"\s*:\s*"([^"]+)".*?"score"\s*:\s*(\d)', line)
                if m:
                    rows.append({"item_id": m[1], "score": int(m[2])})
    return rows


def final_labels():
    import pandas as pd
    lab = pd.read_csv(ROOT / "eval/labels.csv")
    lab = lab[lab["round"] == "main"]
    adj = pd.read_csv(ROOT / "eval/adjudications.csv")
    adj = adj[adj["round"] == "main"].set_index(["diary_id", "lyric_group_id"])
    key = list(zip(lab.diary_id, lab.lyric_group_id))
    lab = lab.assign(score=[int(adj.final_score.get(k, s)) for k, s in zip(key, lab.score)],
                     fatal=[bool(adj.final_fatal.get(k, f)) for k, f in zip(key, lab.fatal)])
    return lab


def load_local():
    import pandas as pd
    diaries = pd.read_csv(ROOT / "data/processed/diaries_split.csv").set_index("file_id")["text"].to_dict()
    catalog = {g["lyric_group_id"]: g["lyrics_text"]
               for g in json.load(open(ROOT / "data/processed/catalog.json", encoding="utf-8"))}
    return diaries, catalog, (ROOT / "eval/rubric.md").read_text(encoding="utf-8")


def cmd_spec(a):
    import pandas as pd
    lab = final_labels()
    split = pd.read_csv(ROOT / "data/processed/diaries_split.csv").set_index("file_id")["split"]
    lab = lab[lab.diary_id.map(split) == "dev"]
    n = lab.groupby("diary_id").size()
    ids = sorted(n[n >= a.min_songs].index)
    rng = random.Random(a.seed)
    ids = rng.sample(ids, a.n)
    spec = {}
    for d in ids:
        gids = sorted(lab[lab.diary_id == d].lyric_group_id)
        rng.shuffle(gids)
        spec[d] = [[f"S{i + 1:02d}", g] for i, g in enumerate(gids)]
    PILOT.mkdir(parents=True, exist_ok=True)
    (PILOT / "spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=0), encoding="utf-8")
    print(f"일기 {len(spec)}편, 쌍 {sum(map(len, spec.values()))}개 → {PILOT / 'spec.json'}")


def gemini_call(model, key, text, temperature):
    body = json.dumps({"contents": [{"role": "user", "parts": [{"text": text}]}],
                       "generationConfig": {"temperature": temperature}}).encode()
    req = urllib.request.Request(f"{API}/models/{model}:generateContent", data=body,
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for i in range(8):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                j = json.load(r)
            parts = j["candidates"][0]["content"].get("parts", [])
            return "".join(p.get("text", "") for p in parts if not p.get("thought")), j.get("usageMetadata", {})
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")
            if e.code == 429 and "PerDay" in msg:
                raise SystemExit("오늘 무료 한도 소진 → 한국시간 17시 이후 다시 실행")
            msg = msg[:200]
            if e.code in (429, 500, 503) and i < 7:
                w = min(60 * (i + 1), 300)
                print(f"  HTTP {e.code}, {w}s 대기: {msg[:100]}", file=sys.stderr)
                time.sleep(w)
                continue
            raise SystemExit(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"  네트워크 오류 {e}, 30s 대기", file=sys.stderr)
            time.sleep(30)
    raise SystemExit("재시도 초과")


def cmd_gemini(a):
    key = os.environ.get("GEMINI_API_KEY") or sys.exit("GEMINI_API_KEY 환경변수가 없습니다.")
    spec = json.loads((PILOT / "spec.json").read_text(encoding="utf-8"))
    if a.pack > 1:
        return run_packed(a, key, spec)
    prompts = build_prompts(spec, *load_local())
    out = PILOT / f"out_{a.model}.jsonl"
    done = {json.loads(l)["diary_id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    with out.open("a", encoding="utf-8") as f:
        for i, p in enumerate(prompts):
            if p["diary_id"] in done:
                continue
            t = time.time()
            text, usage = gemini_call(a.model, key, p["prompt"], a.temperature)
            f.write(json.dumps({"diary_id": p["diary_id"], "model": a.model, "text": text,
                                "latency_s": round(time.time() - t, 2), "usage": usage}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {i + 1}/{len(prompts)} {p['diary_id']} {time.time() - t:.1f}s")
            time.sleep(a.sleep)


def run_packed(a, key, spec):
    tag = f"{a.model}_pack{a.pack}"
    out = PILOT / f"out_{tag}.jsonl"
    done = {json.loads(l)["diary_id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    packs = build_packed(spec, *load_local(), a.pack)
    for i, p in enumerate(packs):
        if set(p["ids"]) <= done:
            continue
        t = time.time()
        text, usage = gemini_call(a.model, key, p["prompt"], a.temperature)
        dt = time.time() - t
        rows = parse_lines(text)
        with out.open("a", encoding="utf-8") as f:
            for d in p["ids"]:
                mine = [r for r in rows if r.get("diary_id") == d]
                f.write(json.dumps({"diary_id": d, "model": tag,
                                    "text": "\n".join(json.dumps(r, ensure_ascii=False) for r in mine),
                                    "latency_s": round(dt / len(p["ids"]), 2), "pack": i, "usage_pack": usage},
                                   ensure_ascii=False) + "\n")
        want = sum(len(spec[d]) for d in p["ids"])
        print(f"  묶음 {i + 1}/{len(packs)}: {len(rows)}/{want}줄, {dt:.0f}s", flush=True)
        time.sleep(a.sleep)


def qwk(x, y, k=4):
    import numpy as np
    O = np.zeros((k, k))
    for i, j in zip(x, y):
        O[i, j] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()


def cmd_score(a):
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    spec = json.loads((PILOT / "spec.json").read_text(encoding="utf-8"))
    lab = final_labels().set_index(["diary_id", "lyric_group_id"])
    rows = []
    for path in a.outputs:
        res = [json.loads(l) for l in open(path, encoding="utf-8")]
        name = res[0]["model"] if res else Path(path).stem
        pairs, picks, lat, miss = [], [], [], 0
        for r in res:
            d = r["diary_id"]
            code2g = dict(spec[d])
            got = {x.get("item_id"): x for x in parse_lines(r["text"]) if x.get("item_id") in code2g}
            miss += len(code2g) - len(got)
            lat.append(r.get("latency_s", np.nan))
            sc = []
            for code, g in spec[d]:
                truth = lab.loc[(d, g)]
                if code in got and str(got[code].get("score")).isdigit() and 0 <= int(got[code]["score"]) <= 3:
                    s = int(got[code]["score"])
                    pairs.append((int(truth.score), s, bool(truth.fatal), bool(got[code].get("fatal"))))
                    sc.append((s, int(truth.score)))
            if sc:
                best = max(s for s, _ in sc)  # LLM이 가장 높게 준 곡들 중 정답 점수 평균 (동점은 평균)
                picks.append(np.mean([t >= 2 for s, t in sc if s == best]))
        t, p, tf, pf = map(np.array, zip(*pairs))
        rows.append({"model": name, "diaries": len(res), "pairs": len(pairs), "missing": miss,
                     "exact": round((t == p).mean(), 3), "within1": round((abs(t - p) <= 1).mean(), 3),
                     "QWK": round(qwk(t, p), 3), "spearman": round(spearmanr(t, p)[0], 3),
                     "bias(pred-truth)": round((p - t).mean(), 2),
                     "fatal_pred/true": f"{pf.sum()}/{tf.sum()}",
                     "pick_P@1": round(float(np.mean(picks)), 3), "latency_s": round(float(np.nanmean(lat)), 1)})
    # 기준선: 같은 후보 묶음에서 무작위로 고를 때 / 최선을 고를 때
    rand = np.mean([np.mean([lab.loc[(d, g)].score >= 2 for _, g in it]) for d, it in spec.items()])
    orac = np.mean([max(lab.loc[(d, g)].score for _, g in it) >= 2 for d, it in spec.items()])
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n같은 후보 묶음에서 무작위 선택 P@1={rand:.3f}, 최선 선택(oracle) P@1={orac:.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec"); s.add_argument("--n", type=int, default=40)
    s.add_argument("--min-songs", type=int, default=5); s.add_argument("--seed", type=int, default=20261208)
    g = sub.add_parser("gemini"); g.add_argument("--model", required=True)
    g.add_argument("--temperature", type=float, default=0.0); g.add_argument("--sleep", type=float, default=5.0)
    g.add_argument("--pack", type=int, default=1, help="요청 하나에 묶을 일기 수")
    c = sub.add_parser("score"); c.add_argument("outputs", nargs="+")
    a = ap.parse_args()
    {"spec": cmd_spec, "gemini": cmd_gemini, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
