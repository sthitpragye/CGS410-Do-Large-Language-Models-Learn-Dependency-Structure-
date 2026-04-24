from src.alignment.wordpiece_mapping import (
    get_word_to_subword_spans,
    get_subword_to_word_map,
    special_token_mask,
    aggregate_all_heads,
    validate_word_ids,
    # New primary API
    build_word_to_token_mapping,
    build_token_to_word_mapping,
    get_token_span,
    get_first_token,
    validate_mapping,
)

from src.alignment.tokenizer_alignment import (
    TokenizerAlignment,
    align_batch as align_tokens_batch,
    summarise_alignment_warnings,
)

from src.alignment.alignment_utils import (
    aggregate_subword_attention,         
    aggregate_batch_attention,
    get_dependency_attention,
    dependency_is_alignable,
    build_dependency_pairs,
    get_relation_positions,
    attend_to_word_pair,
    linear_distance,
    bin_distance,
    mask_special_tokens,
    normalize_rows,
    extract_attention_for_pairs,
)

from src.alignment.dependency_alignment import (
    AlignedDependency,
    DependencyAttentionRecord,
    SentenceAlignmentResult,
    align_sentence,
    align_batch as align_dependencies_batch,
    extract_dependency_attention,
    extract_dependency_attention_batch,
    filter_by_relation,
    filter_by_distance,
    group_by_relation,
    record_summary,
)

__all__ = [
    # wordpiece_mapping — span API
    "get_word_to_subword_spans",
    "get_subword_to_word_map",
    "special_token_mask",
    "aggregate_all_heads",
    "validate_word_ids",
    # wordpiece_mapping — list API (primary)
    "build_word_to_token_mapping",
    "build_token_to_word_mapping",
    "get_token_span",
    "get_first_token",
    "validate_mapping",
    # tokenizer_alignment
    "TokenizerAlignment",
    "align_tokens_batch",
    "summarise_alignment_warnings",
    # alignment_utils
    "aggregate_subword_attention",
    "aggregate_batch_attention",
    "get_dependency_attention",
    "dependency_is_alignable",
    "build_dependency_pairs",
    "get_relation_positions",
    "attend_to_word_pair",
    "linear_distance",
    "bin_distance",
    "mask_special_tokens",
    "normalize_rows",
    "extract_attention_for_pairs",
    # dependency_alignment
    "AlignedDependency",
    "DependencyAttentionRecord",
    "SentenceAlignmentResult",
    "align_sentence",
    "align_dependencies_batch",
    "extract_dependency_attention",
    "extract_dependency_attention_batch",
    "filter_by_relation",
    "filter_by_distance",
    "group_by_relation",
    "record_summary",
]