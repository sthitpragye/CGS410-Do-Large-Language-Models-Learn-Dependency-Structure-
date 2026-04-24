from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from src.alignment.dependency_alignment import (
    AlignedDependency,
    extract_dependency_attention,
)
from src.alignment.tokenizer_alignment import (
    TokenizerAlignment,
    align_sentence,
)
from src.attention.attention_extractor import AttentionExtractor, AttentionResult
from src.config import AlignmentConfig, ExperimentConfig
from src.models.base_model import BaseTransformerModel
from src.preprocessing.ud_parser import Sentence


# ---------------------------------------------------------------------------
# Per-sentence result container
# ---------------------------------------------------------------------------

@dataclass
class SentenceAlignmentResult:
    
    sentence:     Sentence
    attn_result:  AttentionResult
    alignment:    TokenizerAlignment
    dependencies: List[AlignedDependency]

    @property
    def sent_id(self) -> str:
        return self.sentence.sent_id

    @property
    def num_deps(self) -> int:
        return len(self.dependencies)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class AlignmentEngine:

    def __init__(
        self,
        model: BaseTransformerModel,
        cfg:   ExperimentConfig,
    ):
        self.model    = model
        self.cfg      = cfg
        self.strategy = cfg.alignment.subword_aggregation

        self._extractor = AttentionExtractor(
            model      = model,
            use_cache  = cfg.model.use_cache,
            batch_size = cfg.model.batch_size,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        sentences: List[Sentence],
        warn_truncation: bool = False,
    ) -> List[SentenceAlignmentResult]:
        
        print(
            f"[AlignmentEngine] Running on {len(sentences)} sentences "
            f"(strategy={self.strategy!r})"
        )

        # Phase 2: extract attention tensors (cached-aware)
        attn_results: List[AttentionResult] = self._extractor.extract(sentences)

        # Phase 3: align
        output: List[SentenceAlignmentResult] = []
        n_deps_total = 0

        from tqdm import tqdm
        for sent, attn_result in tqdm(zip(sentences, attn_results), total=len(sentences), desc="Aligning dependencies", unit="sent"):
            alignment   = align_sentence(attn_result, strategy=self.strategy,
                                         warn=warn_truncation)
            dep_aligned = extract_dependency_attention(alignment)
            n_deps_total += len(dep_aligned)

            output.append(SentenceAlignmentResult(
                sentence     = sent,
                attn_result  = attn_result,
                alignment    = alignment,
                dependencies = dep_aligned,
            ))

        n_truncated = sum(1 for r in output if r.alignment.truncated_words)
        print(
            f"[AlignmentEngine] Done — "
            f"{n_deps_total} aligned arcs, "
            f"{n_truncated} sentences with truncated words."
        )
        return output

    def run_single(
        self,
        sentence: Sentence,
        warn_truncation: bool = True,
    ) -> SentenceAlignmentResult:
        """Convenience wrapper for a single sentence."""
        return self.run([sentence], warn_truncation=warn_truncation)[0]

    # ------------------------------------------------------------------
    # Flat dependency list
    # ------------------------------------------------------------------

    @staticmethod
    def collect_dependencies(
        results: List[SentenceAlignmentResult],
    ) -> List[AlignedDependency]:
        
        deps: List[AlignedDependency] = []
        for r in results:
            deps.extend(r.dependencies)
        return deps