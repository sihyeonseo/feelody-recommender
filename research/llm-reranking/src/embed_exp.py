"""실험 02 — 임베딩 모델 × 점수 방식 비교 (허브 보정 / 최고 조각).

모델
  e5     : intfloat/multilingual-e5-large (mean pooling, query:/passage: 접두어) — 기존 연구 기준
  bge_m3 : BAAI/bge-m3 (CLS pooling)
  kure   : nlpai-lab/KURE-v1 (BGE-M3를 한국어 검색으로 미세조정, CLS pooling)

점수 방식 (곡 s, 일기 d)
  mean       : cos(d, 곡 조각 벡터의 길이 가중 평균)            ← 기존 방식
  max        : max_c cos(d, 조각 c)                             ← 가장 잘 맞는 조각
  mean_csls  : 2·cos(d, s) − r_s,  r_s = s와 가장 가까운 train 일기 k개의 평균 cos
  max_csls   : max 점수에 같은 허브 보정
  r_s는 train 일기로만 계산해 dev/test 누수가 없다. (CSLS: Conneau et al., 2018)

출력
  runs/exp02/{model}_{method}.jsonl   (dev+test, 상위 10)
  runs/exp02/summary.json             (허브 지표: 1위 최다 곡 빈도, 1위 고유 곡 수, N10 왜도 등)
  vec/{model}.npz                     (fp16 벡터, 이후 증류·분석용)

사용: python src/embed_exp.py --models e5 bge_m3 kure --out /content/out
"""
import argparse, json, re, time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "e5": dict(name="intfloat/multilingual-e5-large", pool="mean", q="query: ", p="passage: "),
    "bge_m3": dict(name="BAAI/bge-m3", pool="cls", q="", p=""),
    "kure": dict(name="nlpai-lab/KURE-v1", pool="cls", q="", p=""),
}
CHUNK, K_SAVE, K_HUB = 384, 10, 10


class Encoder:
    def __init__(self, spec, device):
        self.spec, self.device = spec, device
        self.tok = AutoTokenizer.from_pretrained(spec["name"])
        self.model = AutoModel.from_pretrained(
            spec["name"], torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
        self.commit = getattr(self.model.config, "_commit_hash", None)

    @torch.inference_mode()
    def chunks(self, texts, prefix, bs=16):
        """텍스트를 CHUNK 토큰 조각으로 나눠 조각별 정규화 벡터, 소유 텍스트 번호, 조각 길이를 돌려준다."""
        pre = self.tok.encode(prefix, add_special_tokens=False) if prefix else []
        feats, owners, weights = [], [], []
        for o, t in enumerate(texts):
            ids = self.tok.encode(re.sub(r"\s+", " ", t).strip(), add_special_tokens=False, truncation=False, verbose=False)
            for s in range(0, max(len(ids), 1), CHUNK):
                ch = ids[s:s + CHUNK]
                feats.append([self.tok.cls_token_id] + pre + ch + [self.tok.sep_token_id])
                owners.append(o); weights.append(max(len(ch), 1))
        out = np.zeros((len(feats), self.model.config.hidden_size), dtype=np.float32)
        order = np.argsort([len(f) for f in feats])
        for s in range(0, len(order), bs):
            idx = order[s:s + bs]
            n = max(len(feats[i]) for i in idx)
            ids = torch.full((len(idx), n), self.tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(idx), n), dtype=torch.long)
            for j, i in enumerate(idx):
                ids[j, :len(feats[i])] = torch.tensor(feats[i]); att[j, :len(feats[i])] = 1
            h = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).last_hidden_state.float()
            if self.spec["pool"] == "cls":
                v = h[:, 0]
            else:
                m = att.to(self.device).unsqueeze(-1).float()
                v = (h * m).sum(1) / m.sum(1)
            out[idx] = F.normalize(v, dim=1).cpu().numpy()
        return out, np.array(owners), np.array(weights, dtype=np.float32)


def pool_mean(vecs, owners, weights, n):
    tot = np.zeros((n, vecs.shape[1]), dtype=np.float32)
    np.add.at(tot, owners, vecs * weights[:, None])
    return tot / np.linalg.norm(tot, axis=1, keepdims=True)


def max_by_owner(sim, owners, n):
    """sim: (일기, 조각) → (일기, 곡) 곡별 최고 조각 점수."""
    out = np.full((sim.shape[0], n), -np.inf, dtype=np.float32)
    order = np.argsort(owners, kind="stable")
    so, ss = owners[order], sim[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(so)) + 1]
    out[:, so[starts]] = np.maximum.reduceat(ss, starts, axis=1)
    return out


def hub_stats(rank_top1, rank_top10, gids):
    c1 = Counter(rank_top1)
    c10 = Counter(g for r in rank_top10 for g in r)
    k = np.array([c10.get(g, 0) for g in gids], dtype=float)
    skew = float(((k - k.mean()) ** 3).mean() / (k.std() ** 3 + 1e-9))
    return {"top1_distinct": len(c1), "top1_max_count": max(c1.values()),
            "top1_top5_share": round(sum(v for _, v in c1.most_common(5)) / len(rank_top1), 4),
            "n10_skew": round(skew, 3), "n10_zero_share": round(float((k == 0).mean()), 4),
            "top1_most_common": c1.most_common(10)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--out", type=Path, default=ROOT / "out")
    ap.add_argument("--data", type=Path, default=ROOT / "data/processed")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    groups = json.load(open(a.data / "catalog.json", encoding="utf-8"))
    gids = [g["lyric_group_id"] for g in groups]
    lyrics = [g["lyrics_text"] for g in groups]
    d = pd.read_csv(a.data / "diaries_split.csv")
    tr = np.flatnonzero(d.split.values == "train")
    ev = np.flatnonzero(d.split.isin(["dev", "test"]).values)
    (a.out / "runs").mkdir(parents=True, exist_ok=True); (a.out / "vec").mkdir(parents=True, exist_ok=True)
    print(f"device={dev} songs={len(groups)} diaries train={len(tr)} eval={len(ev)}", flush=True)

    summary = {}
    for m in a.models:
        spec = MODELS[m]; t0 = time.perf_counter()
        enc = Encoder(spec, dev)
        cv, co, cw = enc.chunks(lyrics, spec["p"])
        dv, do, dw = enc.chunks(d.text.tolist(), spec["q"])
        L = pool_mean(cv, co, cw, len(groups))
        D = pool_mean(dv, do, dw, len(d))
        t_enc = time.perf_counter() - t0
        np.savez_compressed(a.out / "vec" / f"{m}.npz", lyric_mean=L.astype(np.float16), chunk=cv.astype(np.float16),
                            chunk_owner=co, chunk_len=cw, diary=D.astype(np.float16), diary_id=d.file_id.values,
                            split=d.split.values, gids=np.array(gids))
        S_mean = D @ L.T                                     # (전체 일기, 곡)
        S_max = max_by_owner(D @ cv.T, co, len(groups))
        scores = {"mean": S_mean, "max": S_max}
        for base in ["mean", "max"]:
            S = scores[base]
            r = np.sort(S[tr], axis=0)[-K_HUB:].mean(0)       # 곡별 허브 정도 (train 일기 기준)
            scores[f"{base}_csls"] = 2 * S - r[None, :]
            summary.setdefault(m, {})[f"hub_r_{base}"] = {gids[i]: round(float(r[i]), 4) for i in np.argsort(-r)[:15]}
        for meth, S in scores.items():
            rows, t1, t10 = [], [], []
            for i in ev:
                top = np.lexsort((np.array(gids), -S[i]))[:K_SAVE]
                rk = [gids[j] for j in top]
                rows.append({"diary_id": d.file_id.iat[i], "split": d.split.iat[i], "ranking": rk})
                t1.append(rk[0]); t10.append(rk)
            with open(a.out / "runs" / f"{m}_{meth}.jsonl", "w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary[m][meth] = hub_stats(t1, t10, gids)
            print(m, meth, {k: v for k, v in summary[m][meth].items() if k != "top1_most_common"}, flush=True)
        summary[m]["commit"] = enc.commit
        summary[m]["encode_sec"] = round(t_enc, 1)
        summary[m]["n_chunks"] = int(len(cv))
        del enc; torch.cuda.empty_cache() if dev == "cuda" else None
    json.dump(summary, open(a.out / "runs" / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done")


if __name__ == "__main__":
    main()
