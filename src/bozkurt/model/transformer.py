"""CausalTransformer: decoder-only model govdesi.

Akis: gom (embedding) -> bloklar (on-norm RMSNorm + nedensel dikkat + SwiGLU)
-> final norm -> paylasimli gomeyle logitler.
Bu surumde KV onbellegi ve uretim yok (v0.2); kayip egitim tarafinin isidir.
Katman bazli dikkat tipi (yerel/global, RoPE tabani) config'den gelir.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.attention import SelfAttention
from bozkurt.model.block import TransformerBlock
from bozkurt.model.ffn import SwiGLU
from bozkurt.model.norm import RMSNorm


class CausalTransformer(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else ModelConfig(
            d_model=512, n_layers=13, n_heads=8, ffn_dim=1408
        )
        self.token_embedding = nn.Embedding(self.config.vocab_size, self.config.d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(self.config, layer_index=index)
            for index in range(self.config.n_layers)
        )
        self.final_norm = RMSNorm(self.config.d_model, self.config.norm_eps)
        self.apply(self._initialize_weights)
        self._initialize_residual_projections()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _initialize_residual_projections(self) -> None:
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, SelfAttention):
                nn.init.normal_(module.out_proj.weight, mean=0.0, std=residual_std)
            elif isinstance(module, SwiGLU):
                nn.init.normal_(module.down_proj.weight, mean=0.0, std=residual_std)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, input_ids: Tensor) -> Tensor:
        if input_ids.ndim != 2:
            raise ValueError("input_ids [batch, sequence] biciminde olmali")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids torch.long olmali")
        seq_len = input_ids.shape[1]
        if seq_len == 0:
            raise ValueError("sira uzunlugu sifir olamaz")
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"sira uzunlugu {seq_len}, azami {self.config.max_seq_len} degerini asiyor"
            )

        hidden = self.token_embedding(input_ids)
        if torch.is_autocast_enabled(input_ids.device.type):
            hidden = hidden.to(torch.get_autocast_dtype(input_ids.device.type))
        if self.config.scale_embedding_by_sqrt_d:
            hidden = hidden * math.sqrt(self.config.d_model)

        for block in self.blocks:
            hidden = block(hidden)

        hidden = self.final_norm(hidden)
        return F.linear(hidden, self.token_embedding.weight)
