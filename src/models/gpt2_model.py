from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from src.models.base_model import BaseTransformerModel


class GPT2Model(BaseTransformerModel):

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        from transformers import GPT2Model as HFGPT2Model
        from transformers import GPT2TokenizerFast

        print(f"[GPT2Model] Loading tokenizer: {self.model_name}")
        self._tokenizer = GPT2TokenizerFast.from_pretrained(self.model_name)

        # GPT-2 has no pad token — assign eos_token as pad
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
            print("[GPT2Model] Set pad_token = eos_token")

        print(f"[GPT2Model] Loading model: {self.model_name} → {self.device}")
        self._model = HFGPT2Model.from_pretrained(
            self.model_name,
            output_attentions=True,
        )
        self._model.eval()
        self._model.to(self.device)

        cfg = self._model.config
        self._num_layers = cfg.n_layer
        self._num_heads  = cfg.n_head

        print(
            f"[GPT2Model] Ready — "
            f"{self._num_layers} layers, {self._num_heads} heads"
        )

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------

    def tokenize(self, sentences: List[List[str]]) -> Dict:

        self._require_loaded()
        encoding = self._tokenizer(
            sentences,
            is_split_into_words=True,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            return_offsets_mapping=False,
        )
        encoding = encoding.to(self.device)
        return encoding

    # ------------------------------------------------------------------
    # Attention extraction
    # ------------------------------------------------------------------

    def get_attention(
        self,
        sentences: List[List[str]],
    ) -> Tuple[torch.Tensor, Dict]:
        
        self._require_loaded()
        encoding = self.tokenize(sentences)

        with torch.no_grad():
            outputs = self._model(
                input_ids      = encoding["input_ids"],
                attention_mask = encoding["attention_mask"],
            )

        # outputs.attentions: tuple of (batch, heads, seq, seq) per layer
        attention = torch.stack(outputs.attentions, dim=1).cpu()

        return attention, encoding

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def word_ids_for_sentence(self, encoding: Dict, batch_idx: int) -> List:
        
        self._require_loaded()
        return encoding.word_ids(batch_index=batch_idx)