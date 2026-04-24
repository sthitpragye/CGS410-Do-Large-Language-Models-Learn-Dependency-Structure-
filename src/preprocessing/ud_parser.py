from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Token:
    
    idx:    int     # 1-based index within sentence (UD convention)
    form:   str     # surface form
    lemma:  str
    upos:   str     # universal POS tag
    head:   int     # 1-based index of syntactic head (0 = root)
    deprel: str     # dependency relation label


@dataclass
class Sentence:
    
    sent_id: str
    text:    str
    tokens:  List[Token] = field(default_factory=list)

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def words(self) -> List[str]:
        """Surface forms as a plain list."""
        return [t.form for t in self.tokens]


    @property
    def dependencies(self) -> List[Tuple[int, int, str]]:
        
        arcs = []
        for token in self.tokens:
            if token.head <= 0:
                continue
            arcs.append((token.head - 1, token.idx - 1, token.deprel))
        return arcs

    @property
    def length(self) -> int:
        return len(self.tokens)

    def __repr__(self) -> str:
        preview = " ".join(self.words[:8])
        if self.length > 8:
            preview += " …"
        return f"Sentence(id={self.sent_id!r}, len={self.length}, text={preview!r})"


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_MULTIWORD_RE = re.compile(r"^\d+-\d+$")   # e.g. "1-2"
_EMPTY_NODE_RE = re.compile(r"^\d+\.\d+$") # e.g. "1.1"


def parse_conllu(path: str | Path) -> List[Sentence]:
    
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CoNLL-U file not found: {path}")

    sentences: List[Sentence] = []
    current_tokens: List[Token] = []
    current_sent_id: str = ""
    current_text:    str = ""
    sentence_count:  int = 0

    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")

            # --- Blank line: sentence boundary ---
            if line == "":
                if current_tokens:
                    sentences.append(
                        Sentence(
                            sent_id=current_sent_id or f"sent_{sentence_count:05d}",
                            text=current_text,
                            tokens=current_tokens,
                        )
                    )
                    sentence_count += 1
                    current_tokens   = []
                    current_sent_id  = ""
                    current_text     = ""
                continue

            # --- Comment lines ---
            if line.startswith("#"):
                if line.startswith("# sent_id"):
                    current_sent_id = line.split("=", 1)[-1].strip()
                elif line.startswith("# text"):
                    current_text = line.split("=", 1)[-1].strip()
                continue

            # --- Token line ---
            fields = line.split("\t")
            if len(fields) < 8:
                # Malformed line — skip gracefully
                continue

            token_id_str = fields[0]

            # Skip multi-word tokens and empty nodes
            if _MULTIWORD_RE.match(token_id_str) or _EMPTY_NODE_RE.match(token_id_str):
                continue

            try:
                token_id = int(token_id_str)
            except ValueError:
                continue

            form   = fields[1]
            lemma  = fields[2]
            upos   = fields[3]
            head_s = fields[6]
            deprel = fields[7]

            # HEAD can be "_" for tokens without annotation
            try:
                head = int(head_s)
            except ValueError:
                head = -1   # mark as unknown

            current_tokens.append(
                Token(
                    idx=token_id,
                    form=form,
                    lemma=lemma,
                    upos=upos,
                    head=head,
                    deprel=deprel,
                )
            )

    # Handle file that doesn't end with a blank line
    if current_tokens:
        sentences.append(
            Sentence(
                sent_id=current_sent_id or f"sent_{sentence_count:05d}",
                text=current_text,
                tokens=current_tokens,
            )
        )

    return sentences


def parse_conllu_split(
    train_path: Optional[str | Path] = None,
    dev_path:   Optional[str | Path] = None,
    test_path:  Optional[str | Path] = None,
) -> dict:
    
    result = {}
    for split, p in [("train", train_path), ("dev", dev_path), ("test", test_path)]:
        if p is not None:
            result[split] = parse_conllu(p)
    return result