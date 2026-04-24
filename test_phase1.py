import sys
from pathlib import Path

# Make sure src/ is importable
sys.path.insert(0, str(Path(__file__).parent))

CONLLU_PATH = "data/en_ewt-ud-train.conllu"

PASS = "\033[92m PASS\033[0m"
FAIL = "\033[91m FAIL\033[0m"
HEAD = "\033[1m{}\033[0m"

failures = 0

def check(label, condition, detail=""):
    global failures
    status = PASS if condition else FAIL
    print(f"  [{status}] {label}" + (f" — {detail}" if detail else ""))
    if not condition:
        failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 1: config.py loads and paths resolve ==="))
# ===========================================================================
try:
    from src.config import (
        PROJECT_ROOT, DATA_DIR, OUTPUTS_DIR, CACHE_DIR,
        ExperimentConfig, DataConfig, ModelConfig,
        get_cache_path, get_result_path,
    )
    check("PROJECT_ROOT exists",    PROJECT_ROOT.exists())
    check("CACHE_DIR auto-created", CACHE_DIR.exists())
    check("PLOTS_DIR auto-created", (OUTPUTS_DIR / "plots").exists())
    check("RESULTS_DIR auto-created",(OUTPUTS_DIR / "results").exists())

    cfg = ExperimentConfig()
    check("Default ExperimentConfig instantiates", cfg.experiment_name == "default")

    cache_p = get_cache_path("bert-base-uncased", "sent_00001")
    check("get_cache_path returns Path", isinstance(cache_p, Path),
          str(cache_p))

except Exception as e:
    print(f"  {FAIL} config.py import crashed: {e}")
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 2: JSON configs load and merge correctly ==="))
# ===========================================================================
try:
    base_json = Path("experiments/config/base.json")
    bert_json = Path("experiments/config/bert.json")
    gpt2_json = Path("experiments/config/gpt2.json")

    check("base.json exists", base_json.exists())
    check("bert.json exists", bert_json.exists())
    check("gpt2.json exists", gpt2_json.exists())

    if base_json.exists() and bert_json.exists():
        bert_cfg = ExperimentConfig.from_json_files(base_json, bert_json)
        check("BERT config name",       bert_cfg.experiment_name == "bert_base_uncased")
        check("BERT model_type",        bert_cfg.model.model_type == "bert")
        check("BERT inherits max_len",  bert_cfg.data.max_sentence_length == 50)
        check("BERT inherits alpha",    bert_cfg.analysis.alpha == 0.05)

    if base_json.exists() and gpt2_json.exists():
        gpt2_cfg = ExperimentConfig.from_json_files(base_json, gpt2_json)
        check("GPT-2 model_type",   gpt2_cfg.model.model_type == "gpt2")
        check("GPT-2 batch_size=8", gpt2_cfg.model.batch_size == 8)

except Exception as e:
    print(f"  {FAIL} config merge crashed: {e}")
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 3: ud_parser.py parses .conllu ==="))
# ===========================================================================
try:
    from src.preprocessing.ud_parser import parse_conllu, Sentence, Token

    if not Path(CONLLU_PATH).exists():
        print(f"  [SKIP] {CONLLU_PATH} not found — download from UD GitHub")
    else:
        sentences = parse_conllu(CONLLU_PATH)
        check("Parses > 0 sentences",   len(sentences) > 0,
              f"got {len(sentences)}")

        s = sentences[0]
        check("Returns Sentence objects",   isinstance(s, Sentence))
        check("Sentence has tokens",        len(s.tokens) > 0)
        check("Tokens have forms",          all(isinstance(t.form, str) for t in s.tokens))
        check("Tokens have int heads",      all(isinstance(t.head, int) for t in s.tokens))
        check(".words returns list of str", all(isinstance(w, str) for w in s.words))

        deps = s.dependencies
        check("dependencies is a list",             isinstance(deps, list))
        if deps:
            h, d, r = deps[0]
            check("Dependency head is 0-based int", isinstance(h, int) and h >= 0,
                  f"head={h}")
            check("Dependency dep  is 0-based int", isinstance(d, int) and d >= 0,
                  f"dep={d}")
            check("Dependency relation is str",     isinstance(r, str) and len(r) > 0,
                  f"rel={r}")

        # Check that root tokens (head==0 in UD) are excluded from .dependencies
        root_tokens = [t for t in s.tokens if t.head == 0]
        root_dep_indices = {d for _, d, _ in s.dependencies}
        # root tokens should not appear as the dependent
        if root_tokens:
            root_0idx = {t.idx - 1 for t in root_tokens}
            check("Root tokens absent from dependencies",
                  root_0idx.isdisjoint(root_dep_indices))

        # Spot-check: no dependency index should exceed sentence length
        n = s.length
        oob = [(h, d, r) for h, d, r in s.dependencies
               if h >= n or d >= n]
        check("No out-of-bounds dependency indices", len(oob) == 0,
              f"{len(oob)} violations" if oob else "")

        print(f"\n  Sample sentence: {s}")
        print(f"  Words:  {s.words}")
        print(f"  First 3 deps (0-based): {s.dependencies[:3]}")

except Exception as e:
    import traceback
    print(f"  {FAIL} ud_parser crashed: {e}")
    traceback.print_exc()
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 4: sentence_filter.py filters correctly ==="))
# ===========================================================================
try:
    from src.preprocessing.sentence_filter import (
        SentenceFilter, by_length, by_relations, by_no_unknown_heads
    )
    from src.preprocessing.ud_parser import Token

    def _make_sentence(length, relations, has_unknown=False):
        from src.preprocessing.ud_parser import Sentence, Token
        tokens = []
        for i in range(1, length + 1):
            head = 0 if i == 1 else i - 1
            if has_unknown and i == length:
                head = -1
            tokens.append(Token(
                idx=i, form=f"w{i}", lemma=f"w{i}",
                upos="NOUN", head=head,
                deprel=relations[(i-1) % len(relations)],
            ))
        return Sentence(sent_id=f"fake_{length}", text="", tokens=tokens)

    short  = _make_sentence(2,  ["nsubj"])
    medium = _make_sentence(10, ["nsubj", "obj"])
    long_  = _make_sentence(60, ["det"])
    unk    = _make_sentence(5,  ["nsubj"], has_unknown=True)

    f_len  = by_length(3, 50)
    check("by_length rejects short",  not f_len(short))
    check("by_length accepts medium", f_len(medium))
    check("by_length rejects long",   not f_len(long_))

    f_rel = by_relations(["nsubj"])
    check("by_relations accepts sentence with nsubj", f_rel(medium))
    check("by_relations rejects sentence without nsubj", not f_rel(long_))

    f_unk = by_no_unknown_heads()
    check("by_no_unknown_heads rejects unknown", not f_unk(unk))
    check("by_no_unknown_heads accepts clean",   f_unk(medium))

    sf = SentenceFilter(filters=[f_len, by_no_unknown_heads()], max_sentences=1)
    result = sf.apply([short, medium, long_, unk])
    check("SentenceFilter.apply caps at max_sentences=1", len(result) == 1)
    check("SentenceFilter.apply kept the medium sentence", result[0] is medium)

except Exception as e:
    import traceback
    print(f"  {FAIL} sentence_filter crashed: {e}")
    traceback.print_exc()
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== TEST 5: data_loader.py end-to-end ==="))
# ===========================================================================
try:
    from src.data_loader import (
        load_sentences, load_sentences_from_config,
        batch_sentences, get_relation_statistics,
    )

    if not Path(CONLLU_PATH).exists():
        print(f"  [SKIP] {CONLLU_PATH} not found")
    else:
        sents = load_sentences(
            CONLLU_PATH,
            min_len=3, max_len=20,
            max_sentences=200,
            sample_seed=42,
        )
        check("load_sentences returns <= 200",  len(sents) <= 200,
              f"got {len(sents)}")
        check("All sentences <= 20 tokens",
              all(s.length <= 20 for s in sents))
        check("All sentences >= 3 tokens",
              all(s.length >= 3  for s in sents))

        # Reproducibility: same seed → same result
        sents2 = load_sentences(
            CONLLU_PATH, min_len=3, max_len=20,
            max_sentences=200, sample_seed=42,
        )
        check("Same seed → same sentence order",
              [s.sent_id for s in sents] == [s.sent_id for s in sents2])

        # Batching
        batches = batch_sentences(sents, batch_size=16)
        total   = sum(len(b) for b in batches)
        check("batch_sentences covers all sentences", total == len(sents))
        check("All batches <= batch_size 16",
              all(len(b) <= 16 for b in batches))

        # Relation stats
        stats = get_relation_statistics(sents)
        check("get_relation_statistics returns dict", isinstance(stats, dict))
        check("nsubj appears in stats", "nsubj" in stats)
        print(f"\n  Top 5 relations: "
              f"{dict(list(stats.items())[:5])}")

        # load_sentences_from_config
        from src.config import ExperimentConfig
        cfg = ExperimentConfig.from_json_files(
            "experiments/config/base.json",
            "experiments/config/bert.json",
        )
        cfg.data.max_sentences = 50
        cfg.data.treebank_path = CONLLU_PATH
        sents_cfg = load_sentences_from_config(cfg)
        check("load_sentences_from_config returns <= 50", len(sents_cfg) <= 50)

except Exception as e:
    import traceback
    print(f"  {FAIL} data_loader crashed: {e}")
    traceback.print_exc()
    failures += 1


# ===========================================================================
print(HEAD.format("\n=== SUMMARY ==="))
# ===========================================================================
if failures == 0:
    print("\033[92m  All tests passed. Phase 1 is solid — move to Phase 2.\033[0m\n")
else:
    print(f"\033[91m  {failures} test(s) failed. Fix before moving on.\033[0m\n")
    sys.exit(1)