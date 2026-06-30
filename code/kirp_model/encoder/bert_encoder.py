"""
BERT Encoder  (§4.4 Stance Contrastive Learning, first half)

Encodes concatenated [original_data | criteria | stance] tokens:
  E = {E_1, ..., E_n} → word embeddings + positional embeddings
  → Multi-layer Transformer (Multi-Head Attention, Residual+LayerNorm,
     Feed-Forward Network, Residual+LayerNorm)
  → h_z = {h_1, ..., h_n}

Returns the [CLS] pooled representation for downstream contrastive
learning and prototype-network classification.
"""

from typing import Optional, Dict, Tuple

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class BERTEncoder(nn.Module):
    """
    Wraps a pre-trained BERT (Japanese: cl-tohoku/bert-base-japanese-v2)
    to produce contextual representations h_z for stance detection.
    """

    def __init__(self,
                 model_name: str = "cl-tohoku/bert-base-japanese-v2",
                 max_seq_length: int = 256,
                 hidden_dropout_prob: float = 0.1,
                 freeze_layers: int = 0):
        super().__init__()
        self.max_seq_length = max_seq_length
        self.bert = AutoModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        config = self.bert.config
        self.hidden_size = config.hidden_size
        self.dropout = nn.Dropout(hidden_dropout_prob)

        # Optionally freeze bottom layers
        if freeze_layers > 0:
            for name, param in self.bert.named_parameters():
                # BERT layers are numbered: encoder.layer.0, 1, ...
                parts = name.split(".")
                if "encoder" in parts and "layer" in parts:
                    layer_idx = int(parts[parts.index("layer") + 1])
                    if layer_idx < freeze_layers:
                        param.requires_grad = False

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                token_type_ids: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            input_ids: (B, L)
            attention_mask: (B, L)
        Returns:
            h_cls: (B, hidden_size)   pooled [CLS] representation
            h_seq: (B, L, hidden_size) full sequence representation
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        # last_hidden_state: (B, L, hidden_size)
        h_seq = outputs.last_hidden_state
        h_cls = h_seq[:, 0, :]          # [CLS] token
        h_cls = self.dropout(h_cls)
        return h_cls, h_seq

    def tokenize(self, texts: list) -> Dict[str, torch.Tensor]:
        """Tokenize a batch of texts, returning model-ready tensors."""
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        return encoded

    @property
    def output_dim(self) -> int:
        return self.hidden_size
