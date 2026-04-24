from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import torch

class BaseTransformerModel(ABC):
    
    # ------------------------------------------------------------------
    # Construction / loading
    # ------------------------------------------------------------------

    def __init__(self, model_cfg):
        
        self.cfg        = model_cfg
        self.model_name = model_cfg.model_name
        self.model_type = model_cfg.model_type
        self.device     = self._resolve_device()

        # Set by subclasses after model is loaded
        self._model     = None
        self._tokenizer = None
        self._num_layers: Optional[int] = None
        self._num_heads:  Optional[int] = None

    @abstractmethod
    def load(self) -> None:
        """
        Download / load the model and tokenizer into memory.
        Must set self._model, self._tokenizer, self._num_layers,
        self._num_heads.
        """

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    @abstractmethod
    def tokenize(
        self,
        sentences: List[List[str]],
    ) -> Dict:
        """
        Tokenize a batch of sentences (given as lists of word strings).

        Parameters
        ----------
        sentences : List[List[str]]
            Each inner list is the .words of a Sentence object.

        Returns
        -------
        dict
            HuggingFace BatchEncoding (input_ids, attention_mask, etc.)
            with tensors already on self.device.
        """

    @abstractmethod
    def get_attention(
        self,
        sentences: List[List[str]],
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Run a forward pass and return attention tensors.

        Parameters
        ----------
        sentences : List[List[str]]
            Batch of tokenized word lists.

        Returns
        -------
        attention : torch.Tensor
            Shape: (batch, layers, heads, seq_len, seq_len)
            Values are softmax attention weights in [0, 1].
        encoding : dict
            The tokenizer output (needed downstream for subword mapping).
        """

    # ------------------------------------------------------------------
    # Metadata properties
    # ------------------------------------------------------------------

    @property
    def num_layers(self) -> int:
        if self._num_layers is None:
            raise RuntimeError("Model not loaded yet. Call .load() first.")
        return self._num_layers

    @property
    def num_heads(self) -> int:
        if self._num_heads is None:
            raise RuntimeError("Model not loaded yet. Call .load() first.")
        return self._num_heads

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------
    # Helpers available to subclasses
    # ------------------------------------------------------------------

    def _resolve_device(self) -> torch.device:
        if self.cfg.force_cpu:
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        # Apple Silicon MPS (macOS)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def _require_loaded(self) -> None:
        if not self.is_loaded:
            raise RuntimeError(
                f"{self.__class__.__name__} is not loaded. Call .load() first."
            )

    def __repr__(self) -> str:
        status = "loaded" if self.is_loaded else "not loaded"
        return (
            f"{self.__class__.__name__}("
            f"model={self.model_name!r}, "
            f"device={self.device}, "
            f"status={status})"
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def load_model(model_cfg) -> BaseTransformerModel:
    
    from src.models.bert_model import BertModel
    from src.models.gpt2_model import GPT2Model

    model_type = model_cfg.model_type.lower()

    if model_type == "bert":
        m = BertModel(model_cfg)
    elif model_type == "gpt2":
        m = GPT2Model(model_cfg)
    else:
        raise ValueError(
            f"Unknown model_type {model_type!r}. "
            "Expected one of: 'bert', 'gpt2'."
        )

    m.load()
    print(f"[ModelFactory] Loaded {m}")
    return m