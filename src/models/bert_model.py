from __future__ import annotations

from typing import Dict, List, Tuple

import torch

from src.models.base_model import BaseTransformerModel


class BertModel(BaseTransformerModel):

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self) -> None:
        from transformers import BertModel as HFBertModel
        from transformers import BertTokenizerFast

        print(f"[BertModel] Loading tokenizer: {self.model_name}")
        self._tokenizer = BertTokenizerFast.from_pretrained(self.model_name)

        print(f"[BertModel] Loading model: {self.model_name} → {self.device}")
        self._model = HFBertModel.from_pretrained(
            self.model_name,
            output_attentions=True,   # always on — we need all heads
        )
        self._model.eval()
        self._model.to(self.device)

        cfg = self._model.config
        self._num_layers = cfg.num_hidden_layers
        self._num_heads  = cfg.num_attention_heads

        print(
            f"[BertModel] Ready — "
            f"{self._num_layers} layers, {self._num_heads} heads"
        )

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------

    def tokenize(self, sentences: List[List[str]]) -> Dict:
        
        self._require_loaded()
        encoding = self._tokenizer(
            sentences,
            is_split_into_words=True,   # words already split
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
            return_offsets_mapping=False,
        )
        # Move tensors to device IN-PLACE so the BatchEncoding object
        # (and its .word_ids() method) is preserved.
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

        # outputs.attentions is a tuple of (batch, heads, seq, seq) — one per layer
        # Stack into (batch, layers, heads, seq, seq)
        attention = torch.stack(outputs.attentions, dim=1).cpu()

        return attention, encoding

    # ------------------------------------------------------------------
    # Convenience: word_ids for a single sentence in the batch
    # ------------------------------------------------------------------

    def word_ids_for_sentence(self, encoding: Dict, batch_idx: int) -> List:
        
        self._require_loaded()
        # Re-encode a single sentence to get word_ids
        # (HF BatchEncoding.word_ids works per-item)
        return encoding.word_ids(batch_index=batch_idx)