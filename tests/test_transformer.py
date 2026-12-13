"""Model govdesi testleri: parametre sayimi, nedensellik, girdi dogrulama."""

import unittest

import torch

from bozkurt.config import MODEL_SIZES, ModelConfig, get_model_config
from bozkurt.model.transformer import CausalTransformer


def small_model() -> CausalTransformer:
    config = ModelConfig(
        d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
        vocab_size=300, max_seq_len=16,
    )
    return CausalTransformer(config)


class TransformerTests(unittest.TestCase):
    def test_parameter_counts_match_config_for_all_sizes(self) -> None:
        for name, config in MODEL_SIZES.items():
            with self.subTest(size=name), torch.device("meta"):
                model = CausalTransformer(config)
                self.assertEqual(model.parameter_count(), config.parameter_count)

    def test_forward_shape_and_finite(self) -> None:
        torch.manual_seed(0)
        model = small_model().eval()
        ids = torch.randint(0, 300, (2, 5))
        with torch.no_grad():
            logits = model(ids)
        self.assertEqual(logits.shape, (2, 5, 300))
        self.assertTrue(torch.isfinite(logits).all())

    def test_causality_end_to_end(self) -> None:
        torch.manual_seed(0)
        model = small_model().eval()
        ids = torch.randint(0, 300, (1, 6))
        changed = ids.clone()
        changed[0, -1] = (changed[0, -1] + 1) % 300
        with torch.no_grad():
            before = model(ids)
            after = model(changed)
        self.assertTrue(torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6))
        self.assertFalse(torch.allclose(before[:, -1], after[:, -1], atol=1e-4))

    def test_embedding_receives_gradient_from_output(self) -> None:
        # Paylasimli gom: hem girdi hem cikis yolundan gradyan almali.
        model = small_model()
        ids = torch.randint(0, 300, (2, 4))
        loss = model(ids).square().mean()
        loss.backward()
        grad = model.token_embedding.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_invalid_inputs_rejected(self) -> None:
        model = small_model()
        with self.assertRaises(ValueError):
            model(torch.randint(0, 300, (5,)))  # tek boyut
        with self.assertRaises(TypeError):
            model(torch.zeros(1, 4))  # float
        with self.assertRaises(ValueError):
            model(torch.empty(1, 0, dtype=torch.long))  # bos sira
        with self.assertRaises(ValueError):
            model(torch.randint(0, 300, (1, 17)))  # azami uzunluk asimi

    def test_flags_change_output_and_counts(self) -> None:
        base = dict(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
        )
        torch.manual_seed(0)
        plain = CausalTransformer(ModelConfig(**base)).eval()
        torch.manual_seed(0)
        flagged = CausalTransformer(
            ModelConfig(**base, sandwich_norm=True, scale_embedding_by_sqrt_d=True)
        ).eval()
        ids = torch.randint(0, 300, (1, 5))
        with torch.no_grad():
            out_plain, out_flag = plain(ids), flagged(ids)
        self.assertFalse(torch.allclose(out_plain, out_flag, atol=1e-4))
        # Parametre sayisi analitik formulle birebir (flag'ler modelde de var).
        with torch.device("meta"):
            flagged_meta = CausalTransformer(flagged.config)
        self.assertEqual(
            flagged_meta.parameter_count(), flagged.config.parameter_count
        )

    def test_final_logit_softcap_bounds_outputs(self) -> None:
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16, final_logit_softcap=5.0,
        )
        model = CausalTransformer(config).eval()
        with torch.no_grad():
            logits = model(torch.randint(0, 300, (2, 4)))
        self.assertTrue((logits.abs() <= 5.0 + 1e-6).all())

    def test_padding_mask_matches_unpadded(self) -> None:
        torch.manual_seed(0)
        model = small_model().eval()
        padded = torch.tensor([[10, 20, 30, 299, 299], [40, 50, 60, 70, 80]])
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
        with torch.no_grad():
            batched = model(padded, attention_mask=mask)
            single = model(padded[0:1, :3])
        self.assertTrue(torch.allclose(batched[0, :3], single[0], atol=1e-5))
        with self.assertRaises(ValueError):
            model(padded, attention_mask=torch.ones(2, 4, dtype=torch.long))
        with self.assertRaises(ValueError):
            model(padded, attention_mask=mask, use_cache=True)

    def test_mtp_heads_shapes_and_trunk_unchanged(self) -> None:
        base = dict(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
        )
        torch.manual_seed(0)
        mtp_model = CausalTransformer(ModelConfig(**base, mtp_depth=2)).eval()
        ids = torch.randint(0, 300, (1, 5))
        with torch.no_grad():
            logits, futures = mtp_model.forward_with_mtp(ids)
            plain_logits = mtp_model(ids)
        self.assertEqual(logits.shape, (1, 5, 300))
        self.assertEqual(len(futures), 2)
        self.assertTrue(all(f.shape == (1, 5, 300) for f in futures))
        # MTP basliklari govdeyi degistirmez: ana logitler forward ile ayni.
        self.assertTrue(torch.allclose(logits, plain_logits, atol=1e-6))
        with torch.device("meta"):
            meta_model = CausalTransformer(ModelConfig(**base, mtp_depth=2))
        self.assertEqual(
            meta_model.parameter_count(), mtp_model.config.parameter_count
        )

    def test_mtp_disabled_by_default(self) -> None:
        with self.assertRaises(RuntimeError):
            small_model().forward_with_mtp(torch.randint(0, 300, (1, 4)))

    def test_embedding_sqrt_d_scale_applied(self) -> None:
        config = ModelConfig(
            d_model=32, n_layers=1, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16, scale_embedding_by_sqrt_d=True,
        )
        model = CausalTransformer(config).eval()
        captured = {}

        def hook(module, args):
            captured["input"] = args[0].detach().clone()

        handle = model.blocks[0].register_forward_pre_hook(hook)
        ids = torch.randint(0, 300, (1, 4))
        with torch.no_grad():
            model(ids)
        handle.remove()
        expected = model.token_embedding(ids) * (32**0.5)
        self.assertTrue(torch.allclose(captured["input"], expected, atol=1e-6))

    def test_default_config_is_50m(self) -> None:
        with torch.device("meta"):
            model = CausalTransformer()
        self.assertEqual(model.config, get_model_config("50m"))
        self.assertEqual(model.parameter_count(), 50_148_864)


class CacheAndGenerateTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = small_model().eval()

    def test_chunked_forward_matches_full(self) -> None:
        ids = torch.randint(0, 300, (1, 6))
        with torch.no_grad():
            full = self.model(ids)
            head, past = self.model(ids[:, :3], use_cache=True)
            tail = self.model(ids[:, 3:], past_key_values=past)
        self.assertEqual(head.shape, (1, 3, 300))
        self.assertTrue(torch.allclose(full[:, 3:], tail, atol=1e-5))

    def test_token_by_token_matches_full(self) -> None:
        ids = torch.randint(0, 300, (1, 6))
        with torch.no_grad():
            full = self.model(ids)
            past = None
            pieces = []
            for index in range(6):
                logits, past = self.model(
                    ids[:, index : index + 1],
                    past_key_values=past,
                    use_cache=True,
                )
                pieces.append(logits)
            stepped = torch.cat(pieces, dim=1)
        self.assertTrue(torch.allclose(full, stepped, atol=1e-5))

    def test_cache_stores_only_kv_heads_under_gqa(self) -> None:
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16, n_kv_heads=2,
        )
        model = CausalTransformer(config).eval()
        with torch.no_grad():
            _, past = model(torch.randint(0, 300, (2, 5)), use_cache=True)
        self.assertEqual(past.length, 5)
        for key, value in past.layers:
            self.assertEqual(key.shape, (2, 2, 5, 8))
            self.assertEqual(value.shape, (2, 2, 5, 8))

    def test_windowed_model_cache_equivalence(self) -> None:
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
            attention_window_size=2, global_layer_interval=2,
        )
        model = CausalTransformer(config).eval()
        ids = torch.randint(0, 300, (1, 6))
        with torch.no_grad():
            full = model(ids)
            _, past = model(ids[:, :4], use_cache=True)
            tail = model(ids[:, 4:], past_key_values=past)
        self.assertTrue(torch.allclose(full[:, 4:], tail, atol=1e-5))

    def test_local_layer_cache_is_bounded_by_window(self) -> None:
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
            attention_window_size=2, global_layer_interval=2,
        )
        model = CausalTransformer(config).eval()
        with torch.no_grad():
            _, past = model(torch.randint(0, 300, (1, 6)), use_cache=True)
        self.assertEqual(past.length, 6)
        # Yerel katman (0): yalnizca pencere kadar KV saklanir.
        self.assertEqual(past.layers[0][0].shape[2], 2)
        # Global katman (1): tam gecmis saklanir.
        self.assertEqual(past.layers[1][0].shape[2], 6)

    def test_gradient_checkpointing_matches_plain(self) -> None:
        base = dict(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
        )
        torch.manual_seed(0)
        plain = CausalTransformer(ModelConfig(**base))
        torch.manual_seed(0)
        checked = CausalTransformer(
            ModelConfig(**base, gradient_checkpointing=True)
        )
        ids = torch.randint(0, 300, (1, 5))
        plain.train(); checked.train()
        out_plain = plain(ids)
        out_checked = checked(ids)
        self.assertTrue(torch.allclose(out_plain, out_checked, atol=1e-6))
        out_checked.sum().backward()
        grad = checked.token_embedding.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())

    def test_static_cache_matches_full_and_tracks_length(self) -> None:
        from bozkurt.model.attention import StaticKVCache

        ids = torch.randint(0, 300, (1, 6))
        cache = StaticKVCache.allocate(
            layer_count=2, batch=1, n_kv_heads=4, capacity=6, head_dim=8,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        with torch.no_grad():
            full = self.model(ids)
            _, cache = self.model(ids[:, :3], static_cache=cache)
            self.assertEqual(cache.length, 3)
            tail, cache = self.model(ids[:, 3:], static_cache=cache)
        self.assertEqual(cache.length, 6)
        self.assertTrue(torch.allclose(full[:, 3:], tail, atol=1e-5))

    def test_static_cache_capacity_overflow_rejected(self) -> None:
        from bozkurt.model.attention import StaticKVCache

        cache = StaticKVCache.allocate(
            layer_count=2, batch=1, n_kv_heads=4, capacity=4, head_dim=8,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        with torch.no_grad():
            with self.assertRaises(ValueError):
                self.model(torch.randint(0, 300, (1, 6)), static_cache=cache)

    def test_static_and_dynamic_cache_conflict_rejected(self) -> None:
        from bozkurt.model.attention import StaticKVCache

        cache = StaticKVCache.allocate(
            layer_count=2, batch=1, n_kv_heads=4, capacity=8, head_dim=8,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        with torch.no_grad():
            _, past = self.model(torch.randint(0, 300, (1, 3)), use_cache=True)
            with self.assertRaises(ValueError):
                self.model(
                    torch.randint(0, 300, (1, 2)),
                    past_key_values=past,
                    static_cache=cache,
                )

    def test_greedy_generate_matches_manual_argmax(self) -> None:
        prompt = torch.randint(0, 300, (1, 3))
        with torch.no_grad():
            expected = prompt.clone()
            for _ in range(4):
                nxt = self.model(expected)[:, -1, :].argmax(dim=-1, keepdim=True)
                expected = torch.cat((expected, nxt), dim=1)
            generated = self.model.generate(prompt, max_new_tokens=4)
        self.assertTrue(torch.equal(generated, expected))

    def test_generate_zero_tokens_returns_prompt(self) -> None:
        prompt = torch.randint(0, 300, (1, 3))
        self.assertTrue(torch.equal(self.model.generate(prompt, 0), prompt))

    def test_generate_stops_at_eos(self) -> None:
        prompt = torch.randint(0, 300, (1, 3))
        with torch.no_grad():
            first = self.model(prompt)[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = self.model.generate(
                prompt, max_new_tokens=10, eos_token_id=int(first.item())
            )
        self.assertEqual(generated.shape, (1, 4))
        self.assertEqual(int(generated[0, -1]), int(first.item()))

    def test_repetition_penalty_formula(self) -> None:
        logits = torch.tensor([[2.0, -2.0, 0.5, 1.0]])
        prefix = torch.tensor([[1, 2, 2, 0]])
        out = CausalTransformer._apply_repetition_penalty(logits, prefix, 2.0)
        # token0: 2/2=1, token1: -2*2=-4, token2: 0.5/2=0.25, token3: degismez
        expected = torch.tensor([[1.0, -4.0, 0.25, 1.0]])
        self.assertTrue(torch.allclose(out, expected))

    def test_generate_with_repetition_penalty_runs(self) -> None:
        prompt = torch.randint(0, 300, (1, 3))
        out = self.model.generate(prompt, max_new_tokens=4, repetition_penalty=2.0)
        self.assertEqual(out.shape, (1, 7))
        with self.assertRaises(ValueError):
            self.model.generate(prompt, max_new_tokens=1, repetition_penalty=0.0)

    def test_left_padded_batch_matches_single_rows(self) -> None:
        padded = torch.tensor([[258, 258, 10, 20, 30], [40, 50, 60, 70, 80]])
        batched = self.model.generate(padded, max_new_tokens=3)
        single0 = self.model.generate(padded[0:1, 2:], max_new_tokens=3)
        single1 = self.model.generate(padded[1:2], max_new_tokens=3)
        self.assertTrue(torch.equal(batched[0, : single0.shape[1]], single0[0]))
        self.assertTrue(torch.equal(batched[1], single1[0]))
        with self.assertRaises(ValueError):
            self.model.generate(
                torch.tensor([[258, 258], [10, 20]]), max_new_tokens=1
            )

    def test_sampling_is_reproducible_with_seed(self) -> None:
        prompt = torch.randint(0, 300, (1, 3))
        torch.manual_seed(123)
        first = self.model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=10)
        torch.manual_seed(123)
        second = self.model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=10)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(first.shape, (1, 8))


class BeamSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.model = small_model().eval()

    def test_beam_shape_prefix_and_determinism(self) -> None:
        prompt = torch.randint(0, 300, (2, 4))
        first = self.model.generate(prompt, max_new_tokens=5, num_beams=3)
        second = self.model.generate(prompt, max_new_tokens=5, num_beams=3)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.equal(first[:, :4], prompt))
        self.assertGreaterEqual(first.shape[1], 5)
        self.assertLessEqual(first.shape[1], 9)

    def test_beam_invalid_combinations_rejected(self) -> None:
        prompt = torch.randint(0, 300, (1, 3))
        with self.assertRaises(ValueError):
            self.model.generate(prompt, 2, num_beams=0)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, 2, num_beams=2, temperature=0.7)
        with self.assertRaises(ValueError):
            self.model.generate(prompt, 2, num_beams=2, top_k=5)

    def test_beam_stops_at_eos_with_best_finished(self) -> None:
        prompt = torch.randint(0, 300, (1, 3))
        with torch.no_grad():
            first_token = int(self.model(prompt)[0, -1].argmax())
        out = self.model.generate(
            prompt, max_new_tokens=10, num_beams=2, eos_token_id=first_token
        )
        self.assertEqual(out.shape, (1, 4))
        self.assertEqual(int(out[0, -1]), first_token)


class SpeculativeTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=32, mtp_depth=2,
        )
        self.model = CausalTransformer(config).eval()

    def test_speculative_matches_greedy(self) -> None:
        prompt = torch.randint(0, 300, (1, 4))
        greedy = self.model.generate(prompt, max_new_tokens=8)
        spec = self.model.generate_speculative(prompt, max_new_tokens=8)
        self.assertTrue(torch.equal(spec, greedy))

    def test_speculative_requires_mtp_heads(self) -> None:
        config = ModelConfig(
            d_model=32, n_layers=1, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16,
        )
        plain = CausalTransformer(config).eval()
        with self.assertRaises(RuntimeError):
            plain.generate_speculative(torch.randint(0, 300, (1, 3)), 4)

    def test_speculative_zero_tokens_and_batch(self) -> None:
        prompt = torch.randint(0, 300, (2, 4))
        self.assertTrue(
            torch.equal(self.model.generate_speculative(prompt, 0), prompt)
        )
        batched = self.model.generate_speculative(prompt, max_new_tokens=6)
        for row_index in range(2):
            single = self.model.generate_speculative(
                prompt[row_index : row_index + 1], max_new_tokens=6
            )
            self.assertTrue(
                torch.equal(batched[row_index, : single.shape[1]], single[0])
            )


class ReviewFixTests(unittest.TestCase):
    def test_static_cache_rejected_during_training(self) -> None:
        from bozkurt.model.attention import StaticKVCache

        model = small_model()  # egitim modunda
        cache = StaticKVCache.allocate(
            layer_count=2, batch=1, n_kv_heads=4, capacity=8, head_dim=8,
            device=torch.device("cpu"), dtype=torch.float32,
        )
        with self.assertRaises(RuntimeError):
            model(torch.randint(0, 300, (1, 3)), static_cache=cache)
        model.eval()
        with torch.no_grad():
            model(torch.randint(0, 300, (1, 3)), static_cache=cache)

    def test_greedy_freezes_finished_rows(self) -> None:
        torch.manual_seed(0)
        model = small_model().eval()
        prompt = torch.randint(0, 300, (2, 3))
        with torch.no_grad():
            first_row_token = int(model(prompt)[0, -1].argmax())
        out = model.generate(prompt, max_new_tokens=6, eos_token_id=first_row_token)
        row0 = out[0]
        generated_part = row0[prompt.shape[1]:]
        eos_positions = (generated_part == first_row_token).nonzero()
        self.assertGreater(eos_positions.shape[0], 0)
        first_eos = int(eos_positions[0])
        # EOS sonrasi tum tokenlar pad (258) olmali.
        self.assertTrue((generated_part[first_eos + 1 :] == 258).all())

    def test_single_row_left_padding_stripped(self) -> None:
        torch.manual_seed(0)
        model = small_model().eval()
        padded = torch.tensor([[258, 258, 10, 20, 30]])
        trimmed = torch.tensor([[10, 20, 30]])
        out_padded = model.generate(padded, max_new_tokens=3)
        out_trimmed = model.generate(trimmed, max_new_tokens=3)
        self.assertTrue(torch.equal(out_padded, out_trimmed))

    def test_checkpointing_with_offset_matches_plain(self) -> None:
        from bozkurt.model.block import TransformerBlock

        config = ModelConfig(
            d_model=32, n_layers=1, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16, gradient_checkpointing=True,
        )
        block = TransformerBlock(config)
        block.train()
        x = torch.randn(1, 5, 32, requires_grad=True)
        block.use_checkpointing = True
        out_checked = block(x, absolute_offset=7)
        block.use_checkpointing = False
        out_plain = block(x, absolute_offset=7)
        self.assertTrue(torch.allclose(out_checked, out_plain, atol=1e-6))

    def test_static_write_offset_gap_rejected(self) -> None:
        from bozkurt.model.attention import StaticKVLayer

        layer = StaticKVLayer(
            key_buffer=torch.empty(1, 2, 8, 4),
            value_buffer=torch.empty(1, 2, 8, 4),
        )
        with self.assertRaises(ValueError):
            layer.write(3, torch.empty(1, 2, 2, 4), torch.empty(1, 2, 2, 4))


class LoopedModelTests(unittest.TestCase):
    def _looped_model(self) -> CausalTransformer:
        config = ModelConfig(
            d_model=32, n_layers=2, n_heads=4, ffn_dim=64,
            vocab_size=300, max_seq_len=16, loop_count=3,
        )
        return CausalTransformer(config).eval()

    def test_looped_chunked_matches_full(self) -> None:
        torch.manual_seed(0)
        model = self._looped_model()
        ids = torch.randint(0, 300, (1, 6))
        with torch.no_grad():
            full = model(ids)
            _, past = model(ids[:, :4], use_cache=True)
            self.assertEqual(len(past.layers), 6)  # 2 benzersiz x 3 yineleme
            tail = model(ids[:, 4:], past_key_values=past)
        self.assertTrue(torch.allclose(full[:, 4:], tail, atol=1e-5))

    def test_looped_generate_and_param_count(self) -> None:
        torch.manual_seed(0)
        model = self._looped_model()
        prompt = torch.randint(0, 300, (1, 3))
        out = model.generate(prompt, max_new_tokens=4)
        self.assertEqual(out.shape, (1, 7))
        with torch.device("meta"):
            meta = CausalTransformer(model.config)
        self.assertEqual(meta.parameter_count(), model.config.parameter_count)


if __name__ == "__main__":
    unittest.main()
