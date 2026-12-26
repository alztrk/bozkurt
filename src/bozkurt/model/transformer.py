"""CausalTransformer: decoder-only model govdesi (v0.4: KV onbellegi, uretim, MTP).

forward(input_ids, past_key_values=None, use_cache=False, logits_to_keep=None)
- use_cache=False: yalnizca logitler doner (varsayilan v0.1 davranisi).
- use_cache=True: (logitler, cache) doner; cache katman basina (K, V) ciftidir
  ve GQA'da KV basligi sayisindadir (bellek kazanci burada).
- logits_to_keep: son N konumun logitleri hesaplanir (uretimde buyuk kazanc).
generate(): greedy (sicaklik 0) veya sicaklik/top-k ornekleme ile token uretir.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from bozkurt.config import ModelConfig
from bozkurt.model.attention import KVCache, KeyValue, SelfAttention, StaticKVCache
from bozkurt.model.block import TransformerBlock
from bozkurt.model.ffn import SwiGLU
from bozkurt.model.mtp import MTPHead
from bozkurt.model.norm import RMSNorm
from bozkurt.model.ternary import QuantizedLinear

Cache = KVCache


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
        self.mtp_heads = nn.ModuleList(
            MTPHead(self.config) for _ in range(self.config.mtp_depth)
        )
        self.apply(self._initialize_weights)
        self._initialize_residual_projections()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _initialize_residual_projections(self) -> None:
        # Loop'lu modelde artik akis (loop_count x katman) kez guncellenir;
        # residual olcegi etkin derinlige gore ayarlanir (loop=1'de ayni).
        residual_std = 0.02 / math.sqrt(2 * self.config.effective_n_layers)
        for module in self.modules():
            if isinstance(module, SelfAttention):
                nn.init.normal_(module.out_proj.weight, mean=0.0, std=residual_std)
                if isinstance(module.out_proj, QuantizedLinear):
                    module.out_proj.resync_after_reinit()
            elif isinstance(module, SwiGLU):
                nn.init.normal_(module.down_proj.weight, mean=0.0, std=residual_std)
                if isinstance(module.down_proj, QuantizedLinear):
                    module.down_proj.resync_after_reinit()

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def _logits_from_hidden(self, hidden: Tensor) -> Tensor:
        logits = F.linear(hidden, self.token_embedding.weight)
        if self.config.final_logit_softcap is not None:
            cap = self.config.final_logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits

    def _run_trunk(
        self,
        input_ids: Tensor,
        past_key_values: Cache | None,
        past_len: int,
        use_cache: bool,
        static_cache: StaticKVCache | None,
        key_padding_mask: Tensor | None = None,
    ) -> tuple[Tensor, list[KeyValue]]:
        hidden = self.token_embedding(input_ids)
        if torch.is_autocast_enabled(input_ids.device.type):
            hidden = hidden.to(torch.get_autocast_dtype(input_ids.device.type))
        exponent = self.config.embedding_scale_exponent
        if exponent == 0.5:
            hidden = hidden * math.sqrt(self.config.d_model)
        elif exponent is not None:
            hidden = hidden * (self.config.d_model ** exponent)

        presents: list[KeyValue] = []
        for loop_index in range(self.config.loop_count):
            if (loop_index > 0 and self.config.loop_detach_between
                    and torch.is_grad_enabled() and self.training):
                # Truncated backprop: gecisler arasi gradyan akisi kesilir
                # (paylasilan agirliklar son gecisten gradyan almaya devam eder).
                hidden = hidden.detach()
            for index, block in enumerate(self.blocks):
                effective_index = loop_index * self.config.n_layers + index
                past = (
                    None
                    if past_key_values is None
                    else past_key_values.layers[effective_index]
                )
                if static_cache is not None:
                    hidden, _ = block(
                        hidden,
                        absolute_offset=past_len,
                        static_layer=static_cache.layers[effective_index],
                    )
                elif use_cache:
                    hidden, present = block(
                        hidden, past, absolute_offset=past_len, use_cache=True
                    )
                    presents.append(present)
                else:
                    hidden = block(
                        hidden,
                        past,
                        absolute_offset=past_len,
                        use_cache=False,
                        key_padding_mask=key_padding_mask,
                    )
        return self.final_norm(hidden), presents

    def forward(
        self,
        input_ids: Tensor,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
        logits_to_keep: int | None = None,
        static_cache: StaticKVCache | None = None,
        attention_mask: Tensor | None = None,
        return_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Cache | StaticKVCache]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids [batch, sequence] biciminde olmali")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids torch.long olmali")
        seq_len = input_ids.shape[1]
        if seq_len == 0:
            raise ValueError("sira uzunlugu sifir olamaz")
        if static_cache is not None and (past_key_values is not None or use_cache):
            raise ValueError("statik cache dinamik cache/use_cache ile birlikte kullanilamaz")
        if static_cache is not None and self.training and torch.is_grad_enabled():
            raise RuntimeError(
                "statik cache yalnizca cikarimdadir; egitimde dinamik cache kullanin "
                "(yerinde yazma geri yayilim surum sayacini bozar)"
            )
        if static_cache is not None and len(static_cache.layers) != self.config.effective_n_layers:
            raise ValueError("statik cache, katman sayisi kadar tampon icermeli")
        if past_key_values is not None and len(past_key_values.layers) != self.config.effective_n_layers:
            raise ValueError("cache, katman sayisi kadar (K, V) cifti icermeli")
        if static_cache is not None:
            past_len = static_cache.length
        else:
            past_len = 0 if past_key_values is None else past_key_values.length
        if self.config.sgf_wells == 0 and past_len + seq_len > self.config.max_seq_len:
            raise ValueError(
                f"toplam uzunluk {past_len + seq_len}, azami "
                f"{self.config.max_seq_len} degerini asiyor"
            )
        if logits_to_keep is not None and not 1 <= logits_to_keep <= seq_len:
            raise ValueError("logits_to_keep bu parcanin uzunlugu icinde olmali")
        key_padding_mask = None
        if attention_mask is not None:
            if past_key_values is not None or static_cache is not None or use_cache:
                raise ValueError("padding maskesi yalnizca cachesiz forward'da desteklenir")
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask, input_ids ile ayni bicimde olmali")
            key_padding_mask = attention_mask.bool().view(
                input_ids.shape[0], 1, 1, seq_len
            )

        if return_hidden and (
            past_key_values is not None
            or static_cache is not None
            or use_cache
            or logits_to_keep is not None
        ):
            raise ValueError(
                "return_hidden yalnizca cachesiz ve logits_to_keep olmayan forward'da desteklenir"
            )
        hidden, presents = self._run_trunk(
            input_ids, past_key_values, past_len, use_cache, static_cache,
            key_padding_mask,
        )
        if return_hidden:
            return hidden
        if logits_to_keep is not None:
            hidden = hidden[:, -logits_to_keep:, :]
        logits = self._logits_from_hidden(hidden)
        if static_cache is not None:
            static_cache.length = past_len + seq_len
            return logits, static_cache
        if use_cache:
            if self.config.sgf_wells > 0 and presents:
                first = presents[0]
                presented = first[0].shape[2] + first[2].shape[2] + first[5].shape[2]
                return logits, KVCache(tuple(presents), int(presented))
            return logits, KVCache(tuple(presents), past_len + seq_len)
        return logits

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        """Cachesiz govde ciktisi (final norm sonrasi gizli durumlar).

        Parcali LM-head kaybi icin kullanilir: logitler egitim dongusunde
        konum parcalari halinde hesaplanabilir.
        """
        if input_ids.ndim != 2:
            raise ValueError("input_ids [batch, sequence] biciminde olmali")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids torch.long olmali")
        if input_ids.shape[1] == 0:
            raise ValueError("sira uzunlugu sifir olamaz")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("sira uzunlugu azami degeri asiyor")
        hidden, _ = self._run_trunk(input_ids, None, 0, False, None)
        return hidden

    def forward_with_mtp(
        self, input_ids: Tensor
    ) -> tuple[Tensor, tuple[Tensor, ...]]:
        """Ana logitler + gelecek konum logitleri (MTP basliklari).

        Yalnizca cachesiz forward; egitim kaybi ve spekülatif taslak
        kullanimi ileride bu ciktilar uzerinden kurulacak.
        """
        if self.config.mtp_depth == 0:
            raise RuntimeError("MTP basliklari bu konfigurasyonda kapali")
        if input_ids.ndim != 2:
            raise ValueError("input_ids [batch, sequence] biciminde olmali")
        if input_ids.dtype != torch.long:
            raise TypeError("input_ids torch.long olmali")
        seq_len = input_ids.shape[1]
        if seq_len == 0:
            raise ValueError("sira uzunlugu sifir olamaz")
        if seq_len > self.config.max_seq_len:
            raise ValueError("sira uzunlugu azami degeri asiyor")

        hidden, _ = self._run_trunk(input_ids, None, 0, False, None)
        logits = self._logits_from_hidden(hidden)
        futures = tuple(
            head(hidden, self.token_embedding.weight) for head in self.mtp_heads
        )
        futures = tuple(
            cap * torch.tanh(f / cap) if self.config.final_logit_softcap else f
            for f in futures
        )
        return logits, futures

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        eos_token_id: int = 257,
        repetition_penalty: float = 1.0,
        pad_token_id: int | None = 258,
        num_beams: int = 1,
        beam_length_penalty: float = 0.0,
    ) -> Tensor:
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens negatif olamaz")
        if temperature < 0:
            raise ValueError("sicaklik negatif olamaz")
        if top_k is not None and not 1 <= top_k <= self.config.vocab_size:
            raise ValueError("top_k, sozluk boyutu icinde olmali")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty pozitif olmali")
        if num_beams < 1:
            raise ValueError("num_beams en az 1 olmali")
        if num_beams > 1 and temperature != 0.0:
            raise ValueError("beam search yalnizca greedy (sicaklik=0) ile kullanilir")
        if num_beams > 1 and top_k is not None:
            raise ValueError("top_k, beam search ile birlikte kullanilamaz")
        if beam_length_penalty < 0:
            raise ValueError("beam_length_penalty negatif olamaz")
        if (self.config.latent_kv_dim is not None or self.config.sgf_wells > 0) and num_beams > 1:
            raise ValueError("latent/SGF beam search desteklemiyor (statik cache gerekli)")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids bos olmayan [batch, sequence] olmali")
        if self.config.sgf_wells == 0 and input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("istem azami uzunlugu asiyor")

        # Sol-padding: baslangictaki pad tokenlari soyulur, satirlar tek tek
        # uretilir ve ciktilar saga pad_token_id ile hizalanir.
        if pad_token_id is not None:
            trimmed_rows = []
            stripped_any = False
            for row in input_ids:
                start = 0
                while start < row.shape[0] and int(row[start]) == pad_token_id:
                    start += 1
                if start == row.shape[0]:
                    raise ValueError("satir yalnizca pad token iceriyor")
                stripped_any = stripped_any or start > 0
                trimmed_rows.append(row[start:])
            if stripped_any:
                outputs = [
                    self.generate(
                        row.unsqueeze(0),
                        max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        eos_token_id=eos_token_id,
                        repetition_penalty=repetition_penalty,
                        pad_token_id=None,
                        num_beams=num_beams,
                        beam_length_penalty=beam_length_penalty,
                    )
                    for row in trimmed_rows
                ]
                width = max(out.shape[1] for out in outputs)
                assembled = torch.full(
                    (len(outputs), width),
                    pad_token_id,
                    dtype=input_ids.dtype,
                    device=input_ids.device,
                )
                for index, out in enumerate(outputs):
                    assembled[index, : out.shape[1]] = out[0]
                return assembled

        if num_beams > 1:
            return self._beam_search(
                input_ids,
                max_new_tokens,
                num_beams=num_beams,
                eos_token_id=eos_token_id,
                repetition_penalty=repetition_penalty,
                length_penalty_alpha=beam_length_penalty,
                pad_token_id=pad_token_id if pad_token_id is not None else eos_token_id,
            )

        if self.config.latent_kv_dim is not None or self.config.sgf_wells > 0:
            return self._generate_dynamic(
                input_ids,
                max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                eos_token_id=eos_token_id,
                repetition_penalty=repetition_penalty,
                pad_token_id=pad_token_id,
            )

        was_training = self.training
        self.eval()
        generated = input_ids
        try:
            remaining = min(
                max_new_tokens, self.config.max_seq_len - input_ids.shape[1]
            )
            if remaining == 0:
                return generated
            capacity = input_ids.shape[1] + remaining
            if torch.is_autocast_enabled(input_ids.device.type):
                cache_dtype = torch.get_autocast_dtype(input_ids.device.type)
            else:
                cache_dtype = next(self.parameters()).dtype
            static_cache = StaticKVCache.allocate(
                layer_count=self.config.effective_n_layers,
                batch=input_ids.shape[0],
                n_kv_heads=self.config.effective_kv_heads(),
                capacity=capacity,
                window_sizes=[self.config.layer_window_size(i) for i in range(self.config.effective_n_layers)],
                head_dim=self.config.head_dim,
                device=input_ids.device,
                dtype=cache_dtype,
            )
            logits, static_cache = self.forward(
                input_ids, static_cache=static_cache, logits_to_keep=1
            )
            next_logits = logits[:, -1, :].float()
            finished = torch.zeros(
                input_ids.shape[0], dtype=torch.bool, device=input_ids.device
            )
            pad_value = pad_token_id if pad_token_id is not None else eos_token_id
            for step in range(remaining):
                if repetition_penalty != 1.0:
                    next_logits = self._apply_repetition_penalty(
                        next_logits, generated, repetition_penalty
                    )
                sampled = self._sample_next(next_logits, temperature, top_k)
                # Bitmis satirlar dondurulur: EOS sonrasi pad token yazilir.
                next_token = torch.where(
                    finished.view(-1, 1),
                    torch.full_like(sampled, pad_value),
                    sampled,
                )
                generated = torch.cat((generated, next_token), dim=1)
                finished = finished | (next_token.squeeze(1) == eos_token_id)
                if bool(finished.all()):
                    break
                if step == remaining - 1:
                    break
                logits, static_cache = self.forward(
                    next_token,
                    static_cache=static_cache,
                    logits_to_keep=1,
                )
                next_logits = logits[:, -1, :].float()
            return generated
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def _beam_search(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        num_beams: int,
        eos_token_id: int,
        repetition_penalty: float,
        length_penalty_alpha: float,
        pad_token_id: int,
    ) -> Tensor:
        """Beam search: her satirda K hipotez kumülatif log-olasilikla yasar.

        EOS ureten en iyi hipotez 'bitmis' listesine girer; canli isinlar
        EOS haric tokenlarla surer. Final secim uzunluk cezasina gore yapilir
        (alpha=0: ham kumülatif puan).
        """
        was_training = self.training
        self.eval()
        try:
            batch, prompt_len = input_ids.shape
            remaining = min(
                max_new_tokens, self.config.max_seq_len - prompt_len
            )
            if remaining == 0:
                return input_ids
            vocab = self.config.vocab_size
            if torch.is_autocast_enabled(input_ids.device.type):
                cache_dtype = torch.get_autocast_dtype(input_ids.device.type)
            else:
                cache_dtype = next(self.parameters()).dtype
            cache = StaticKVCache.allocate(
                layer_count=self.config.effective_n_layers,
                batch=batch * num_beams,
                n_kv_heads=self.config.effective_kv_heads(),
                capacity=prompt_len + remaining,
                window_sizes=[self.config.layer_window_size(i) for i in range(self.config.effective_n_layers)],
                head_dim=self.config.head_dim,
                device=input_ids.device,
                dtype=cache_dtype,
            )
            seqs = input_ids.repeat_interleave(num_beams, dim=0)
            logits, cache = self.forward(
                seqs, static_cache=cache, logits_to_keep=1
            )
            next_logits = logits[:, -1, :].float()
            scores = torch.full(
                (batch, num_beams), float("-inf"),
                device=input_ids.device, dtype=torch.float32,
            )
            scores[:, 0] = 0.0
            finished: list[list[tuple[float, list[int]]]] = [
                [] for _ in range(batch)
            ]

            for step in range(remaining):
                if repetition_penalty != 1.0:
                    next_logits = self._apply_repetition_penalty(
                        next_logits, seqs, repetition_penalty
                    )
                logp = torch.log_softmax(next_logits, dim=-1).view(
                    batch, num_beams, vocab
                )
                candidates = scores.unsqueeze(-1) + logp

                eos_scores = candidates[:, :, eos_token_id]
                best_eos_score, best_eos_beam = eos_scores.max(dim=1)
                for row in range(batch):
                    if torch.isfinite(best_eos_score[row]):
                        parent = row * num_beams + int(best_eos_beam[row])
                        finished[row].append(
                            (
                                float(best_eos_score[row]),
                                seqs[parent].tolist() + [eos_token_id],
                            )
                        )

                live = candidates.clone()
                live[:, :, eos_token_id] = float("-inf")
                flat_values, flat_indices = torch.topk(
                    live.view(batch, num_beams * vocab), num_beams, dim=-1
                )
                parent_beam = flat_indices // vocab
                next_tokens = flat_indices % vocab
                parent_global = (
                    torch.arange(batch, device=input_ids.device).view(-1, 1)
                    * num_beams
                    + parent_beam
                ).reshape(-1)

                seqs = seqs[parent_global]
                written = cache.length
                for layer in cache.layers:
                    # Yalnizca yazilmis dilim siralanir; tam kapasite kopyalanmaz.
                    layer.key_buffer[:, :, :written, :] = layer.key_buffer[
                        :, :, :written, :
                    ].index_select(0, parent_global)
                    layer.value_buffer[:, :, :written, :] = layer.value_buffer[
                        :, :, :written, :
                    ].index_select(0, parent_global)
                scores = flat_values
                seqs = torch.cat((seqs, next_tokens.reshape(-1, 1)), dim=1)

                # Erken bitirme: her satirda bitmis havuz dolmasi yetmez; canli
                # isinlarin ham skoru bitmis en iyiyi gecemiyorsa dur (alpha>0'da durma).
                if length_penalty_alpha == 0.0 and all(
                    finished[row]
                    and max(s for s, _ in finished[row]) >= float(scores[row].max())
                    for row in range(batch)
                ):
                    break
                if step == remaining - 1:
                    break
                logits, cache = self.forward(
                    seqs[:, -1:], static_cache=cache, logits_to_keep=1
                )
                next_logits = logits[:, -1, :].float()

            def final_key(item: tuple[float, list[int]]) -> float:
                score, tokens = item
                generated_len = max(1, len(tokens) - prompt_len)
                if length_penalty_alpha > 0:
                    return score / (generated_len**length_penalty_alpha)
                return score

            outputs: list[list[int]] = []
            for row in range(batch):
                pool = list(finished[row])
                # Canli isinlar da havuza girer: bitmis aday, yuksek skorlu
                # canlidan (uzunluk sinirina ulasmis) otomatik galip sayilmaz.
                for beam in range(num_beams):
                    pool.append(
                        (
                            float(scores[row, beam]),
                            seqs[row * num_beams + beam].tolist(),
                        )
                    )
                pool.sort(key=final_key, reverse=True)
                outputs.append(pool[0][1])
            width = max(len(row) for row in outputs)
            assembled = torch.full(
                (batch, width), pad_token_id,
                dtype=input_ids.dtype, device=input_ids.device,
            )
            for index, row in enumerate(outputs):
                assembled[index, : len(row)] = torch.tensor(
                    row, dtype=input_ids.dtype, device=input_ids.device
                )
            return assembled
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def _generate_dynamic(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        eos_token_id: int,
        repetition_penalty: float,
        pad_token_id: int | None,
    ) -> Tensor:
        """Latent KV icin dinamik cache'li uretim (statik yol latent desteklemez)."""
        was_training = self.training
        self.eval()
        try:
            if self.config.sgf_wells > 0:
                remaining = max_new_tokens  # sunulan uzunluk frame ile sinirli
            else:
                remaining = min(
                    max_new_tokens, self.config.max_seq_len - input_ids.shape[1]
                )
            if remaining == 0:
                return input_ids
            generated = input_ids
            logits, cache = self.forward(
                input_ids, use_cache=True, logits_to_keep=1
            )
            next_logits = logits[:, -1, :].float()
            finished = torch.zeros(
                input_ids.shape[0], dtype=torch.bool, device=input_ids.device
            )
            pad_value = pad_token_id if pad_token_id is not None else eos_token_id
            for step in range(remaining):
                if repetition_penalty != 1.0:
                    next_logits = self._apply_repetition_penalty(
                        next_logits, generated, repetition_penalty
                    )
                sampled = self._sample_next(next_logits, temperature, top_k)
                next_token = torch.where(
                    finished.view(-1, 1),
                    torch.full_like(sampled, pad_value),
                    sampled,
                )
                generated = torch.cat((generated, next_token), dim=1)
                finished = finished | (next_token.squeeze(1) == eos_token_id)
                if bool(finished.all()) or step == remaining - 1:
                    break
                logits, cache = self.forward(
                    next_token,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                next_logits = logits[:, -1, :].float()
            return generated
        finally:
            self.train(was_training)

    @torch.inference_mode()
    def generate_speculative(
        self,
        input_ids: Tensor,
        max_new_tokens: int,
        eos_token_id: int = 257,
        pad_token_id: int = 258,
    ) -> Tensor:
        """MTP basliklarini taslak olarak kullanan greedy spekülatif uretim.

        Ana model dogrulamasi kayipsizdir: cikti, generate(temperature=0)
        ile birebir ayni tokenlari uretir. Satirlar bagimsiz islenir;
        farkli uzunluklar saga pad_token_id ile doldurulur.
        """
        if self.config.mtp_depth == 0:
            raise RuntimeError("spekulatif uretim MTP basliklari gerektirir")
        if self.config.latent_kv_dim is not None:
            raise RuntimeError("latent KV spekülatif uretimi desteklemiyor")
        if self.config.sgf_wells > 0:
            raise RuntimeError("SGF spekülatif uretimi desteklemiyor")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens negatif olamaz")
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids bos olmayan [batch, sequence] olmali")
        if max_new_tokens == 0:
            return input_ids
        outputs = [
            self._speculative_row(row, max_new_tokens, eos_token_id)
            for row in input_ids
        ]
        width = max(len(row) for row in outputs)
        assembled = torch.full(
            (len(outputs), width), pad_token_id,
            dtype=input_ids.dtype, device=input_ids.device,
        )
        for index, row in enumerate(outputs):
            assembled[index, : len(row)] = torch.tensor(
                row, dtype=input_ids.dtype, device=input_ids.device
            )
        return assembled

    def _speculative_row(
        self, prompt: Tensor, max_new_tokens: int, eos_token_id: int
    ) -> list[int]:
        device = prompt.device
        effective_new = min(
            max_new_tokens, self.config.max_seq_len - prompt.shape[0]
        )
        target_len = prompt.shape[0] + effective_new
        if effective_new == 0:
            return prompt.tolist()
        if torch.is_autocast_enabled(device.type):
            cache_dtype = torch.get_autocast_dtype(device.type)
        else:
            cache_dtype = next(self.parameters()).dtype
        cache = StaticKVCache.allocate(
            layer_count=self.config.effective_n_layers,
            batch=1,
            n_kv_heads=self.config.effective_kv_heads(),
            capacity=target_len,
            window_sizes=[self.config.layer_window_size(i) for i in range(self.config.effective_n_layers)],
            head_dim=self.config.head_dim,
            device=device,
            dtype=cache_dtype,
        )
        hidden, _ = self._run_trunk(
            prompt.unsqueeze(0), None, 0, False, cache
        )
        cache.length = prompt.shape[0]
        fed = prompt.tolist()
        hidden_last = hidden[:, -1:, :]
        logits_last = self._logits_from_hidden(hidden_last)[:, -1, :]

        while len(fed) < target_len:
            first = int(logits_last.argmax(dim=-1).item())
            futures = [
                int(head(hidden_last, self.token_embedding.weight).argmax(dim=-1).item())
                for head in self.mtp_heads
            ]
            block = ([first] + futures)[: target_len - len(fed)]
            block_tensor = torch.tensor([block], dtype=torch.long, device=device)
            hidden_block, _ = self._run_trunk(
                block_tensor, None, len(fed), False, cache
            )
            logits_block = self._logits_from_hidden(hidden_block)[0]
            predicted = logits_block.argmax(dim=-1).tolist()

            accepted = 1
            while accepted < len(block) and block[accepted] == predicted[accepted - 1]:
                accepted += 1
            bonus = int(predicted[accepted - 1])

            previous_len = len(fed)
            fed.extend(block[:accepted])
            cache.reset_length(len(fed))  # reddedilen yazilar geri alinir
            new_tokens = block[:accepted]
            if eos_token_id in new_tokens:
                stop_at = previous_len + new_tokens.index(eos_token_id)
                return fed[: stop_at + 1]
            if len(fed) >= target_len:
                break
            if bonus == eos_token_id:
                fed.append(bonus)
                break
            hidden_last = hidden_block[:, accepted - 1 : accepted, :]
            logits_last = logits_block[accepted - 1].unsqueeze(0)
        return fed

    @staticmethod
    def _apply_repetition_penalty(
        logits: Tensor, prefix: Tensor, penalty: float
    ) -> Tensor:
        """Daha once gorunen tokenlarin logitlerini cezalandirir (HF formulu)."""
        adjusted = logits.clone()
        for row_index in range(prefix.shape[0]):
            seen = torch.unique(prefix[row_index])
            scores = adjusted[row_index, seen]
            adjusted[row_index, seen] = torch.where(
                scores < 0, scores * penalty, scores / penalty
            )
        return adjusted

    @staticmethod
    def _sample_next(
        logits: Tensor, temperature: float, top_k: int | None
    ) -> Tensor:
        if temperature == 0.0:
            return logits.argmax(dim=-1, keepdim=True)
        scaled = logits / temperature
        if top_k is not None:
            threshold = torch.topk(scaled, top_k, dim=-1).values[:, -1, None]
            scaled = scaled.masked_fill(scaled < threshold, -torch.inf)
        return torch.multinomial(torch.softmax(scaled, dim=-1), num_samples=1)
