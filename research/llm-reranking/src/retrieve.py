"""기존 연구의 검색 시스템 4종을 일기 분할셋에 실행해 순위를 저장한다.

시스템
  bm25      : 한국어 문자 bigram BM25
  e5        : multilingual-E5-large 의미 검색 (384토큰 조각 가중 평균)
  e5_kure   : E5 상위 30 → KURE-Reranker-nano 재순위
  hybrid    : E5 상위 30 + BM25 1위 → KURE 재순위 (기존 연구의 최종 방식)

사용: python src/retrieve.py --splits dev test --out runs/
"""
import argparse, json, math, re, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
E5, E5_REV = "intfloat/multilingual-e5-large", "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3"
RR, RR_REV = "nlpai-lab/KURE-Reranker-nano", "ad02a90a6bb00811bc9bfe9fdf2f0fdb7f89ad64"
CHUNK = 384
K_SAVE = 10  # 시스템별로 저장할 순위 길이


# ---------- BM25 (기존 연구와 동일) ----------
def grams(text):
    for w in re.findall(r"[가-힣a-z0-9]+", text.lower()):
        if len(w) == 1:
            yield w
        else:
            yield from (w[i:i + 2] for i in range(len(w) - 1))


class BM25:
    def __init__(self, texts):
        self.postings, lengths = defaultdict(list), []
        for i, t in enumerate(texts):
            c = Counter(grams(t))
            lengths.append(sum(c.values()))
            for tok, f in c.items():
                self.postings[tok].append((i, f))
        self.n = len(texts)
        self.norm = 1.2 * (0.25 + 0.75 * np.asarray(lengths) / np.mean(lengths))

    def scores(self, q):
        s = np.zeros(self.n)
        for tok in set(grams(q)):
            docs = self.postings.get(tok, ())
            idf = math.log1p((self.n - len(docs) + 0.5) / (len(docs) + 0.5))
            for i, f in docs:
                s[i] += idf * f * 2.2 / (f + self.norm[i])
        return s


# ---------- E5 (조각 가중 평균, 기존 연구와 동일) ----------
class E5Encoder:
    def __init__(self, device):
        self.tok = AutoTokenizer.from_pretrained(E5, revision=E5_REV)
        self.model = AutoModel.from_pretrained(E5, revision=E5_REV, use_safetensors=True,
                                               torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts, prefix, bs=16):
        pre = self.tok.encode(prefix, add_special_tokens=False)
        feats, owners, weights = [], [], []
        for o, t in enumerate(texts):
            ids = self.tok.encode(re.sub(r"\s+", " ", t).strip(), add_special_tokens=False, truncation=False, verbose=False)
            for s in range(0, len(ids), CHUNK):
                ch = ids[s:s + CHUNK]
                # [CLS] prefix + 조각 [SEP] — transformers 버전에 무관하게 직접 구성
                feats.append([self.tok.cls_token_id] + pre + ch + [self.tok.sep_token_id])
                owners.append(o); weights.append(len(ch))
        tot = np.zeros((len(texts), self.model.config.hidden_size)); w = np.zeros(len(texts))
        order = np.argsort([len(f) for f in feats])  # 길이순 배치로 패딩 절약
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            n = max(len(feats[i]) for i in idx)
            ids = torch.full((len(idx), n), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), n), dtype=torch.long)
            for j, i in enumerate(idx):
                ids[j, :len(feats[i])] = torch.tensor(feats[i]); att[j, :len(feats[i])] = 1
            b = {"input_ids": ids.to(self.device), "attention_mask": att.to(self.device)}
            h = self.model(**b).last_hidden_state.float()
            m = b["attention_mask"].unsqueeze(-1).float()
            v = F.normalize((h * m).sum(1) / m.sum(1), dim=1).cpu().numpy()
            for j, i in enumerate(idx):
                tot[owners[i]] += weights[i] * v[j]; w[owners[i]] += weights[i]
        tot /= w[:, None]
        return tot / np.linalg.norm(tot, axis=1, keepdims=True)


class Reranker:
    def __init__(self, device):
        self.tok = AutoTokenizer.from_pretrained(RR, revision=RR_REV)
        cfg = AutoConfig.from_pretrained(RR, revision=RR_REV); cfg.reference_compile = False
        self.model = AutoModelForSequenceClassification.from_pretrained(
            RR, revision=RR_REV, config=cfg, attn_implementation="eager", use_safetensors=True).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def score(self, diary, lyrics, bs=8):
        out = []
        for s in range(0, len(lyrics), bs):
            b = self.tok([diary] * len(lyrics[s:s + bs]), lyrics[s:s + bs], max_length=512, padding=True,
                         truncation=True, return_token_type_ids=False, return_tensors="pt").to(self.device)
            out.extend(self.model(**b).logits.reshape(-1).float().tolist())
        return np.array(out)


def topk(scores, ids, k):
    return sorted(range(len(scores)), key=lambda i: (-float(scores[i]), ids[i]))[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["dev", "test"])
    ap.add_argument("--out", type=Path, default=ROOT / "runs")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    groups = json.load(open(ROOT / "data/processed/catalog.json", encoding="utf-8"))
    gids = [g["lyric_group_id"] for g in groups]
    lyrics = [g["lyrics_text"] for g in groups]
    d = pd.read_csv(ROOT / "data/processed/diaries_split.csv")
    d = d[d.split.isin(a.splits)]
    if a.limit:
        d = d.head(a.limit)
    print(f"device={dev} diaries={len(d)} groups={len(groups)}", flush=True)

    enc = E5Encoder(dev)
    cache = ROOT / "data/processed/e5_lyrics.npy"
    if cache.exists():
        L = np.load(cache)
    else:
        t = time.perf_counter(); L = enc.encode(lyrics, "passage: "); np.save(cache, L)
        print(f"lyrics embedded {time.perf_counter() - t:.0f}s", flush=True)
    bm, rr = BM25(lyrics), Reranker(dev)

    a.out.mkdir(parents=True, exist_ok=True)
    runs = {k: [] for k in ["bm25", "e5", "e5_kure", "hybrid"]}
    for n, r in enumerate(d.itertuples(), 1):
        t0 = time.perf_counter()
        sb = bm.scores(r.text); t1 = time.perf_counter()
        q = enc.encode([r.text], "query: ")[0]; se = L @ q
        if dev == "cuda": torch.cuda.synchronize()
        t2 = time.perf_counter()
        e30 = topk(se, gids, 30); b1 = topk(sb, gids, 1)[0]
        pool = e30 + ([b1] if b1 not in e30 else [])
        sr = rr.score(r.text, [lyrics[i] for i in pool]); t3 = time.perf_counter()
        # e5_kure: E5 30개만 재순위, hybrid: 31개 재순위
        s30 = {i: sr[pool.index(i)] for i in e30}
        s31 = {i: sr[pool.index(i)] for i in pool}
        def order(sc):
            return [i for i in sorted(sc, key=lambda i: (-sc[i], gids[i]))][:K_SAVE]
        base = {"diary_id": r.file_id, "split": r.split}
        runs["bm25"].append({**base, "ranking": [gids[i] for i in topk(sb, gids, K_SAVE)], "ms": (t1 - t0) * 1e3})
        runs["e5"].append({**base, "ranking": [gids[i] for i in e30[:K_SAVE]], "ms": (t2 - t1) * 1e3})
        runs["e5_kure"].append({**base, "ranking": [gids[i] for i in order(s30)], "ms": (t3 - t1) * 1e3})
        runs["hybrid"].append({**base, "ranking": [gids[i] for i in order(s31)], "ms": (t3 - t0) * 1e3,
                               "bm25_added": b1 not in e30})
        if n % 50 == 0 or n == len(d):
            print(f"{n}/{len(d)}", flush=True)
    for k, rows in runs.items():
        with open(a.out / f"{k}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(k, "median ms", np.median([x["ms"] for x in rows]).round(1))


if __name__ == "__main__":
    main()
