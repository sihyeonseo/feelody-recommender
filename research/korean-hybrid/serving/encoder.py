"""Pinned Feelody E5 encoder. Derived from the original research implementation."""
import re,sys
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
CHUNK_TOKENS=384
def normalize(text): return re.sub(r"\s+", " ", text).strip()

class Encoder:
    def __init__(self, source, revision=None, local=False, device="cpu"):
        options = {"local_files_only": local, "trust_remote_code": False}
        if revision:
            options["revision"] = revision
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
        self.model = AutoModel.from_pretrained(source, use_safetensors=True, **options)
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.limit = min(int(self.model.config.max_position_embeddings), 512)

    def encode(self, texts, prefix, batch_size=8, progress=False):
        # Split token IDs directly: no decoding/re-tokenizing, overlap, or silent truncation.
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        if CHUNK_TOKENS + len(prefix_ids) + self.tokenizer.num_special_tokens_to_add(False) > self.limit:
            raise ValueError("조각 크기가 모델 입력 한도를 넘습니다.")
        features, owners, weights, stats = [], [], [], []
        for owner, text in enumerate(texts):
            token_ids = self.tokenizer.encode(normalize(text), add_special_tokens=False,
                                              truncation=False, verbose=False)
            if not token_ids:
                raise ValueError("토큰으로 변환할 내용이 없습니다.")
            count = 0
            for start in range(0, len(token_ids), CHUNK_TOKENS):
                chunk = token_ids[start:start + CHUNK_TOKENS]
                feature = self.tokenizer.prepare_for_model(
                    prefix_ids + chunk, add_special_tokens=True, truncation=False,
                    return_attention_mask=True, return_token_type_ids=False,
                )
                if len(feature["input_ids"]) > self.limit:
                    raise ValueError("입력 한도 초과: 자동 절단하지 않고 중단합니다.")
                features.append(feature)
                owners.append(owner)
                weights.append(len(chunk))
                count += 1
            stats.append({"content_tokens": len(token_ids), "chunks": count})
        totals = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float64)
        total_weights = np.zeros(len(texts), dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, len(features), batch_size):
                end = min(start + batch_size, len(features))
                batch = self.tokenizer.pad(features[start:end], padding=True, return_tensors="pt")
                batch = {key: value.to(self.device) for key, value in batch.items()}
                hidden = self.model(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                # Masked mean pooling follows the E5 model card. Padding must not contribute.
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                vectors = F.normalize(pooled, p=2, dim=1).cpu().numpy().astype(np.float64)
                for offset, vector in enumerate(vectors):
                    i = start + offset
                    totals[owners[i]] += weights[i] * vector
                    total_weights[owners[i]] += weights[i]
                if progress:
                    print(f"임베딩 조각 {end}/{len(features)}", file=sys.stderr, flush=True)
        totals /= total_weights[:, None]
        norms = np.linalg.norm(totals, axis=1, keepdims=True)
        if not np.isfinite(totals).all() or np.any(norms <= 0):
            raise ValueError("유효하지 않은 임베딩이 생성되었습니다.")
        return totals / norms, stats
