from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import torch

from src.config import get_cache_path
from src.data_loader import batch_sentences
from src.models.base_model import BaseTransformerModel
from src.preprocessing.ud_parser import Sentence


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------

@dataclass
class AttentionResult:
    sentence:   Sentence
    attention:  torch.Tensor
    encoding:   Dict
    word_ids:   List
    from_cache: bool = False


# ---------------------------------------------------------------------------
# Extractor
# ---------------------------------------------------------------------------

class AttentionExtractor:

    def __init__(
        self,
        model:      BaseTransformerModel,
        use_cache:  bool = True,
        batch_size: int  = 16,
    ):
        self.model      = model
        self.use_cache  = use_cache
        self.batch_size = batch_size

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, sentences: List[Sentence]) -> List[AttentionResult]:
        
        results: List[Optional[AttentionResult]] = [None] * len(sentences)
        idx_map: Dict[int, int] = {}   # original_position → needs_compute

        # --- fill from cache ---
        to_compute: List[int] = []
        for i, sent in enumerate(sentences):
            if self.use_cache:
                cached = self._load_cache(sent)
                if cached is not None:
                    results[i] = cached
                    continue
            to_compute.append(i)

        n_cached  = len(sentences) - len(to_compute)
        n_compute = len(to_compute)
        print(
            f"[AttentionExtractor] {len(sentences)} sentences — "
            f"{n_cached} from cache, {n_compute} to compute"
        )

        if not to_compute:
            return results  # type: ignore[return-value]

        # --- compute in batches ---
        compute_sentences = [sentences[i] for i in to_compute]
        batches = batch_sentences(compute_sentences, self.batch_size)

        computed: List[AttentionResult] = []
        from tqdm import tqdm
        for batch in tqdm(batches, desc="Extracting attention", unit="batch"):
            batch_results = self._extract_batch(batch)
            computed.extend(batch_results)

            if self.use_cache:
                for res in batch_results:
                    self._save_cache(res)

        # --- Merge back into original order ---
        for orig_pos, result in zip(to_compute, computed):
            results[orig_pos] = result

        return results  # type: ignore[return-value]

    def extract_single(self, sentence: Sentence) -> AttentionResult:
        
        return self.extract([sentence])[0]

    # ------------------------------------------------------------------
    # Batch processing
    # ------------------------------------------------------------------

    def _extract_batch(self, batch: List[Sentence]) -> List[AttentionResult]:
        
        word_lists = [s.words for s in batch]

        # attention: (batch, layers, heads, seq_len, seq_len)
        attention_batch, encoding_batch = self.model.get_attention(word_lists)

        results = []
        for i, sent in enumerate(batch):
            # Slice out this sentence's attention (strip padding)
            attn_i = self._strip_padding(attention_batch[i], encoding_batch, i)

            # Per-sentence encoding (batch_size=1 view)
            enc_i = self._slice_encoding(encoding_batch, i)

            word_ids = self.model.word_ids_for_sentence(encoding_batch, i)

            results.append(AttentionResult(
                sentence   = sent,
                attention  = attn_i,
                encoding   = enc_i,
                word_ids   = word_ids,
                from_cache = False,
            ))
        return results

    # ------------------------------------------------------------------
    # Padding removal
    # ------------------------------------------------------------------

    def _strip_padding(
        self,
        attn:     torch.Tensor,   # (layers, heads, seq_len, seq_len)
        encoding: Dict,
        batch_idx: int,
    ) -> torch.Tensor:
        
        mask   = encoding["attention_mask"][batch_idx]   # (seq_len,)
        n_real = int(mask.sum().item())
        return attn[:, :, :n_real, :n_real]

    # ------------------------------------------------------------------
    # Encoding slicing
    # ------------------------------------------------------------------

    @staticmethod
    def _slice_encoding(encoding, batch_idx: int):
        
        return {k: v[batch_idx : batch_idx + 1] for k, v in encoding.items()
                if isinstance(v, torch.Tensor)}

    # ------------------------------------------------------------------
    # Cache I/O
    # ------------------------------------------------------------------

    def _cache_path(self, sentence: Sentence) -> Path:
        return get_cache_path(self.model.model_name, sentence.sent_id)

    def _save_cache(self, result: AttentionResult) -> None:
        path = self._cache_path(result.sentence)
        torch.save(
            {
                "attention": result.attention,
                "word_ids":  result.word_ids,
            },
            path,
        )

    def _load_cache(self, sentence: Sentence) -> Optional[AttentionResult]:
        path = self._cache_path(sentence)
        if not path.exists():
            return None
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
            return AttentionResult(
                sentence   = sentence,
                attention  = data["attention"],
                encoding   = {},       # not cached — not needed after extraction
                word_ids   = data["word_ids"],
                from_cache = True,
            )
        except Exception as e:
            print(f"[AttentionExtractor] Cache read failed for {path}: {e}. Recomputing.")
            return None