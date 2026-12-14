"""실험 03 — 감정 카드 검색(B, B+), LLM 재순위(C), 작은 모델을 가르칠 점수(D)에 필요한 GPU 작업.

  B   : 일기 원문 ↔ 곡 카드
  B+  : 일기 카드 ↔ 곡 카드
  C   : 기존 검색(e5_mean_csls) 상위 10곡을 LLM이 채점해 다시 줄 세우기
  D   : train 일기에 LLM 점수 붙이기 (평가용 일기는 쓰지 않는다)

점수는 cos와 허브 보정(CSLS) 두 가지. 허브 정도는 train 일기로만 잰다(dev/test 누수 없음).
"""
import json, random
from pathlib import Path

import numpy as np

K_HUB = 10
MODELS = ["e5", "kure"]


def card_text(c):
    return f"{', '.join(c['emotions'])}. {c['arc']} {c['summary']}"


def load_cards(path):
    return {r["id"]: card_text(r) for r in map(json.loads, open(path, encoding="utf-8"))}


def pick_diaries(df, graded, n_train=300, seed=20261214):
    """일기 카드를 만들 일기: 채점된 평가 일기 375편 먼저, 그다음 허브 보정 기준용 train 일기."""
    tr = sorted(df.loc[df["split"] == "train", "file_id"])
    return sorted(graded), random.Random(seed).sample(tr, n_train)


def csls(S_eval, S_train):
    r = np.sort(S_train, axis=0)[-K_HUB:].mean(0)
    return 2 * S_eval - r[None, :]


def top(S, gids, k):
    g = np.array(gids)
    return [[gids[j] for j in np.lexsort((g, -row))[:k]] for row in S]


def write_run(path, ids, split, ranks):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d, r in zip(ids, ranks):
            f.write(json.dumps({"diary_id": d, "split": split[d], "ranking": r}, ensure_ascii=False) + "\n")


def embed(df, catalog, song_cards, diary_cards, graded, hub_ids, out, device="cuda"):
    """B·B+ 순위를 out/에 저장하고, D에서 채점할 train 일기별 곡 목록(train_spec.json)을 만든다."""
    import torch
    import embed_exp as X
    out = Path(out)
    if (out / "train_spec.json").exists():
        print("임베딩 단계는 이미 끝남"); return
    gids = sorted(catalog)
    text, split = df.set_index("file_id")["text"].to_dict(), df.set_index("file_id")["split"].to_dict()
    train = sorted(d for d in text if split[d] == "train")
    ev = sorted(graded)
    assert all(split[d] != "train" for d in ev) and all(split[d] == "train" for d in hub_ids)
    assert not set(gids) - set(song_cards), "곡 카드가 모자랍니다"
    assert not (set(ev) | set(hub_ids)) - set(diary_cards), "일기 카드가 모자랍니다 (위 셀을 다시 실행)"
    keep = {}
    for m in MODELS:
        spec = X.MODELS[m]
        enc = X.Encoder(spec, device)

        def vec(texts, prefix):
            return X.pool_mean(*enc.chunks(texts, prefix), len(texts))
        song = vec([song_cards[g] for g in gids], spec["p"])
        raw_ev, raw_tr = vec([text[d] for d in ev], spec["q"]), vec([text[d] for d in train], spec["q"])
        card_ev, card_tr = vec([diary_cards[d] for d in ev], spec["q"]), vec([diary_cards[d] for d in hub_ids], spec["q"])
        for name, a, b in [("B", raw_ev, raw_tr), ("Bplus", card_ev, card_tr)]:
            S, T = a @ song.T, b @ song.T
            for meth, M in [("cos", S), ("csls", csls(S, T))]:
                r = top(M, gids, 10)
                write_run(out / f"{name}_{m}_{meth}.jsonl", ev, split, r)
                first = [x[0] for x in r]
                print(f"{name}_{m}_{meth}: 1위 곡 종류 {len(set(first))}, 최다 {max(map(first.count, set(first)))}회", flush=True)
        if m == "e5":
            lyr = vec([catalog[g] for g in gids], spec["p"])
            A, Bt = raw_tr @ lyr.T, raw_tr @ song.T
            keep = {"A": top(csls(A, A), gids, 200), "B": top(csls(Bt, Bt), gids, 10)}
        del enc
        if device == "cuda":
            torch.cuda.empty_cache()
    rng, spec_tr = random.Random(20261214), {}
    for d, a, b in zip(train, keep["A"], keep["B"]):  # 상위권 6곡 + 애매한 곡 2곡 (쉬운 오답도 배우게)
        pick = rng.sample(a[:10], 3)
        pick += rng.sample([g for g in b if g not in pick], 3)
        pick += rng.sample([g for g in a[10:] if g not in pick], 2)
        rng.shuffle(pick)
        spec_tr[d] = [[f"S{i + 1:02d}", g] for i, g in enumerate(pick)]
    items = list(spec_tr.items()); rng.shuffle(items)  # 중간에 멈춰도 무작위 표본이 되게
    (out / "train_spec.json").write_text(json.dumps(dict(items), ensure_ascii=False), encoding="utf-8")
    print("train 일기", len(items), "편의 채점 목록 저장")


def rerank_spec(run_lines, graded, seed=20261214):
    """검색 순위를 LLM이 눈치채지 못하게 곡 순서를 섞는다. dev 일기를 먼저 처리한다."""
    rng, rows = random.Random(seed), [r for r in run_lines if r["diary_id"] in graded]
    spec = {}
    for r in sorted(rows, key=lambda r: (r["split"], r["diary_id"])):
        g = list(r["ranking"]); rng.shuffle(g)
        spec[r["diary_id"]] = [[f"S{i + 1:02d}", x] for i, x in enumerate(g)]
    return spec
