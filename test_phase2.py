import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

CONLLU_PATH  = "data/en_ewt-ud-train.conllu"
N_SENTENCES  = 4     # small — just enough to test batching
BATCH_SIZE   = 2

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"
SKIP = "\033[93m SKIP\033[0m"
HEAD = "\033[1m{}\033[0m"

failures = 0

def check(label, condition, detail=""):
    global failures
    status = PASS if condition else FAIL
    print(f"  [{status}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        failures += 1

def skip(label, reason=""):
    print(f"  [{SKIP}] {label}" + (f" — {reason}" if reason else ""))


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

def load_test_sentences():
    from src.data_loader import load_sentences
    return load_sentences(
        CONLLU_PATH, min_len=3, max_len=20,
        max_sentences=N_SENTENCES, sample_seed=0,
    )


# ===========================================================================
print(HEAD.format("\n=== TEST 1: base_model.py — factory and guards ==="))
# ===========================================================================
try:
    from src.models.base_model import load_model
    from src.config import ModelConfig

    # Unloaded guard
    from src.models.bert_model import BertModel
    cfg_dummy = ModelConfig(model_name="bert-base-uncased", model_type="bert")
    m = BertModel(cfg_dummy)
    raised = False
    try:
        _ = m.num_layers
    except RuntimeError:
        raised = True
    check("Unloaded model raises RuntimeError on .num_layers", raised)

    # Bad model_type
    bad_cfg = ModelConfig(model_name="x", model_type="unknown_xyz")
    raised2 = False
    try:
        load_model(bad_cfg)
    except ValueError:
        raised2 = True
    check("load_model raises ValueError for unknown model_type", raised2)

    # Device resolves without crashing
    import torch
    check("Device resolves to a torch.device", isinstance(m.device, torch.device),
          str(m.device))

except Exception as e:
    import traceback
    print(f"  {FAIL} base_model crashed: {e}")
    traceback.print_exc()
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 2: bert_model.py — load + tokenize + attention ==="))
# ===========================================================================
try:
    import torch
    from src.config import ModelConfig
    from src.models.bert_model import BertModel

    cfg = ModelConfig(model_name="bert-base-uncased", model_type="bert",
                      force_cpu=True, batch_size=BATCH_SIZE)
    bert = BertModel(cfg)
    bert.load()

    check("BertModel.is_loaded", bert.is_loaded)
    check("num_layers == 12", bert.num_layers == 12,
          f"got {bert.num_layers}")
    check("num_heads == 12",  bert.num_heads == 12,
          f"got {bert.num_heads}")

    # Tokenize two short sentences
    words = [["The", "cat", "sat"], ["Dogs", "bark"]]
    enc   = bert.tokenize(words)

    check("tokenize returns input_ids",      "input_ids"      in enc)
    check("tokenize returns attention_mask", "attention_mask" in enc)
    check("input_ids batch dim == 2", enc["input_ids"].shape[0] == 2)

    # word_ids
    wids = bert.word_ids_for_sentence(enc, 0)
    check("word_ids is a list", isinstance(wids, list))
    check("word_ids has Nones for special tokens",
          wids[0] is None,   # [CLS]
          f"first word_id = {wids[0]}")

    # get_attention
    attn, enc2 = bert.get_attention(words)
    check("attention is a Tensor",             isinstance(attn, torch.Tensor))
    check("attention shape[0] (batch) == 2",   attn.shape[0] == 2,
          f"shape={attn.shape}")
    check("attention shape[1] (layers) == 12", attn.shape[1] == 12,
          f"shape={attn.shape}")
    check("attention shape[2] (heads) == 12",  attn.shape[2] == 12,
          f"shape={attn.shape}")
    check("attention values in [0,1]",
          float(attn.min()) >= 0.0 and float(attn.max()) <= 1.0,
          f"min={float(attn.min()):.4f}, max={float(attn.max()):.4f}")
    check("attention rows sum to ~1 (softmax)",
          abs(float(attn[0, 0, 0, 0].sum()) - 1.0) < 0.01,
          f"row sum = {float(attn[0,0,0,0].sum()):.4f}")
    check("attention on CPU", attn.device.type == "cpu")

except Exception as e:
    import traceback
    print(f"  {FAIL} bert_model crashed: {e}")
    traceback.print_exc()
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 3: gpt2_model.py — load + tokenize + attention ==="))
# ===========================================================================
try:
    import torch
    from src.config import ModelConfig
    from src.models.gpt2_model import GPT2Model

    cfg = ModelConfig(model_name="gpt2", model_type="gpt2",
                      force_cpu=True, batch_size=BATCH_SIZE)
    gpt2 = GPT2Model(cfg)
    gpt2.load()

    check("GPT2Model.is_loaded", gpt2.is_loaded)
    check("num_layers == 12", gpt2.num_layers == 12,
          f"got {gpt2.num_layers}")
    check("num_heads == 12",  gpt2.num_heads == 12,
          f"got {gpt2.num_heads}")

    words = [["The", "cat", "sat"], ["Dogs", "bark"]]
    enc   = gpt2.tokenize(words)

    check("tokenize returns input_ids",      "input_ids"      in enc)
    check("tokenize returns attention_mask", "attention_mask" in enc)

    attn, enc2 = gpt2.get_attention(words)
    check("attention is a Tensor",             isinstance(attn, torch.Tensor))
    check("attention shape[1] (layers) == 12", attn.shape[1] == 12,
          f"shape={attn.shape}")
    check("attention shape[2] (heads) == 12",  attn.shape[2] == 12,
          f"shape={attn.shape}")
    check("attention values in [0,1]",
          float(attn.min()) >= 0.0 and float(attn.max()) <= 1.0)
    check("attention on CPU", attn.device.type == "cpu")

    # Causal mask: upper triangle (excluding diagonal) should be 0
    a00 = attn[0, 0, 0]   # first layer, first head, first sentence
    n   = a00.shape[-1]
    upper = a00[0, 1:]     # first token attending to future tokens
    check("GPT-2 causal: first token attends only to itself",
          float(upper.sum()) < 1e-5,
          f"upper sum = {float(upper.sum()):.6f}")

    # word_ids
    wids = gpt2.word_ids_for_sentence(enc, 0)
    check("GPT-2 word_ids is a list", isinstance(wids, list))

except Exception as e:
    import traceback
    print(f"  {FAIL} gpt2_model crashed: {e}")
    traceback.print_exc()
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 4: attention_extractor.py ==="))
# ===========================================================================
try:
    import torch
    import shutil
    from src.config import CACHE_DIR, ModelConfig
    from src.models.bert_model import BertModel
    from src.attention.attention_extractor import AttentionExtractor, AttentionResult

    if not Path(CONLLU_PATH).exists():
        skip("AttentionExtractor tests", f"{CONLLU_PATH} not found")
    else:
        sentences = load_test_sentences()

        # Use a temp cache dir so tests don't pollute the real cache
        test_cache = CACHE_DIR / "_test_phase2"
        test_cache.mkdir(parents=True, exist_ok=True)

        cfg  = ModelConfig(model_name="bert-base-uncased", model_type="bert",
                           force_cpu=True, batch_size=BATCH_SIZE, use_cache=True)
        bert = BertModel(cfg)
        bert.load()

        extractor = AttentionExtractor(
            model=bert, use_cache=True, batch_size=BATCH_SIZE
        )

        # Monkey-patch cache path to use test dir
        original_cache_path = extractor._cache_path
        extractor._cache_path = lambda s: test_cache / f"bert-base-uncased_{s.sent_id}.pt"

        # --- Extract (compute) ---
        results = extractor.extract(sentences)

        check("extract returns one result per sentence",
              len(results) == len(sentences),
              f"{len(results)} vs {len(sentences)}")
        check("all results are AttentionResult",
              all(isinstance(r, AttentionResult) for r in results))
        check("none from cache on first run",
              all(not r.from_cache for r in results))

        r0 = results[0]
        check("attention is Tensor",   isinstance(r0.attention, torch.Tensor))
        check("attention has 4 dims",  r0.attention.ndim == 4,
              f"shape={r0.attention.shape}")
        check("attention dim0 == num_layers",
              r0.attention.shape[0] == bert.num_layers,
              f"{r0.attention.shape[0]} vs {bert.num_layers}")
        check("attention dim1 == num_heads",
              r0.attention.shape[1] == bert.num_heads,
              f"{r0.attention.shape[1]} vs {bert.num_heads}")

        # seq_len should match actual token count (not max padded length)
        seq_len = r0.attention.shape[2]
        check("attention seq_len > 0",   seq_len > 0, f"seq_len={seq_len}")
        check("attention is square",
              r0.attention.shape[2] == r0.attention.shape[3],
              f"{r0.attention.shape[2]} vs {r0.attention.shape[3]}")

        check("word_ids is a list",    isinstance(r0.word_ids, list))
        check("word_ids non-empty",    len(r0.word_ids) > 0)
        check("sentence preserved",    r0.sentence is sentences[0])

        # --- Cache: second run should load from disk ---
        results2 = extractor.extract(sentences)
        check("second run loads from cache",
              all(r.from_cache for r in results2))
        check("cached attention matches computed",
              torch.allclose(results[0].attention, results2[0].attention))

        # --- Attention values sanity ---
        check("attention values in [0,1]",
              float(r0.attention.min()) >= 0.0 and
              float(r0.attention.max()) <= 1.0)

        # --- Padding strip: seq_len should not exceed sentence length + 2 ([CLS],[SEP]) ---
        sent_len = sentences[0].length
        check("seq_len <= sentence_length + 2 special tokens",
              seq_len <= sent_len + 2,
              f"seq_len={seq_len}, sent_len={sent_len}")

        # Cleanup test cache
        shutil.rmtree(test_cache)
        print("  [INFO] Test cache cleaned up.")

except Exception as e:
    import traceback
    print(f"  {FAIL} attention_extractor crashed: {e}")
    traceback.print_exc()
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== SUMMARY ==="))
# ===========================================================================
if failures == 0:
    print("\033[92m  All tests passed. Phase 2 is solid — move to Phase 3.\033[0m\n")
else:
    print(f"\033[91m  {failures} test(s) failed. Fix before moving on.\033[0m\n")
    sys.exit(1)