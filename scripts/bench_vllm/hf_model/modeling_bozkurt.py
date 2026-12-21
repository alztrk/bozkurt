"""Bozkurt HF modeli (vLLM Transformers backend ile servis icin).

Bozkurt 50M dense decoder'i Llama ile ayni katman yapisini kullanir
(MHA, SwiGLU, RMSNorm, tam RoPE, tied embedding). Tek fark gomme ciktisinin
sqrt(d_model) ile olceklenmesidir. Bu yuzden model LlamaModel'den turetilir ve
yalnizca gomme olcegi uygulanir; agirlik adlari standart HF/Llama adlaridir.

Config ve model ayni dosyada tanimlidir: HF dinamik modul yukleyicisi, model
dosyasindan yerel bir config modulune yapilan import'u harici paket sanip
reddediyor (bkz. README'deki tuzaklar).

`prepare_model.py` checkpoint'i bu adlarla yazar (bkz. README).
"""

import torch
from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel
from transformers.modeling_outputs import BaseModelOutputWithPast


class BozkurtConfig(LlamaConfig):
    """LlamaConfig + gomme olcegi; model_type ozel oldugu icin AutoConfig
    cozumlemesi auto_map uzerinden bu sinifa gelir."""

    model_type = "bozkurt"

    def __init__(self, embedding_scale: str = "sqrt_d", **kwargs) -> None:
        super().__init__(**kwargs)
        # "sqrt_d": hidden = embedding(x) * sqrt(hidden_size); "none": olcek yok.
        self.embedding_scale = embedding_scale


class BozkurtModel(LlamaModel):
    """Llama govdesi + gomme cikti olcegi (Bozkurt'a ozgu tek fark)."""

    config_class = BozkurtConfig

    def __init__(self, config) -> None:
        super().__init__(config)
        scale = getattr(config, "embedding_scale", "sqrt_d")
        if scale == "sqrt_d":
            self.embed_scale = float(config.hidden_size) ** 0.5
        elif scale in (None, "none", 1, 1.0):
            self.embed_scale = 1.0
        else:
            raise ValueError(f"bilinmeyen embedding_scale: {scale!r}")

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids) * self.embed_scale
            input_ids = None
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )


class BozkurtForCausalLM(LlamaForCausalLM):
    """Cikti basligi (tied lm_head) - Llama ile ayni."""

    config_class = BozkurtConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config) -> None:
        super().__init__(config)
        # Govdeyi BozkurtModel ile degistir (LlamaModel yerine) ve yeniden bagla.
        self.model = BozkurtModel(config)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
