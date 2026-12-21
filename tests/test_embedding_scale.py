"""Gomme olcekleme ablasyonu (P2) yardimcisinin dogrulugu.

`apply_embed_scale` yalniz gomme CIKTISINI olcekler; tied cikti basliginin
agirligi degismemelidir. d**0,5, mevcut `scale_embedding_by_sqrt_d`
bayragiyla ayni hesabi vermelidir.
"""

import math
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from learn_eff_pilot import apply_embed_scale  # noqa: E402
from bozkurt.config import ModelConfig  # noqa: E402
from bozkurt.model.transformer import CausalTransformer  # noqa: E402


def _config(**overrides):
    base = dict(vocab_size=260, d_model=32, n_layers=2, n_heads=4,
                ffn_dim=64, max_seq_len=16)
    return ModelConfig(**base, **overrides)


def _model(seed=0, **overrides):
    torch.manual_seed(seed)
    return CausalTransformer(_config(**overrides)).eval()


def test_sqrt_d_flag_and_exponent_half_are_equivalent():
    ids = torch.randint(0, 64, (3, 8))
    with_flag = _model(scale_embedding_by_sqrt_d=True)
    with_hook = _model(scale_embedding_by_sqrt_d=False)
    apply_embed_scale(with_hook, 0.5)
    with torch.no_grad():
        torch.testing.assert_close(with_hook(ids), with_flag(ids),
                                   atol=1e-6, rtol=0)


def test_head_weight_is_not_scaled():
    ids = torch.randint(0, 64, (2, 8))
    model = _model()
    head_before = model.token_embedding.weight.detach().clone()
    apply_embed_scale(model, 0.5)
    with torch.no_grad():
        logits = model(ids)
    torch.testing.assert_close(model.token_embedding.weight, head_before,
                               atol=0, rtol=0)
    # logits hala ayni tied agirlikla hesaplanir
    with torch.no_grad():
        hidden = model.hidden_states(ids)
        expected = torch.nn.functional.linear(hidden, head_before)
    torch.testing.assert_close(logits, expected, atol=0, rtol=0)


def test_zero_exponent_is_identity():
    ids = torch.randint(0, 64, (2, 8))
    plain = _model()
    hooked = _model()
    apply_embed_scale(hooked, 0.0)
    with torch.no_grad():
        torch.testing.assert_close(hooked(ids), plain(ids), atol=0, rtol=0)


def test_scale_is_d_model_exponent():
    ids = torch.randint(0, 64, (2, 8))
    model = _model()
    with torch.no_grad():
        raw = torch.nn.functional.embedding(ids, model.token_embedding.weight)
    apply_embed_scale(model, 0.25)
    with torch.no_grad():
        scaled = model.token_embedding(ids)
    torch.testing.assert_close(scaled, raw * math.pow(32, 0.25),
                               atol=0, rtol=0)


def test_embedding_scale_config_matches_legacy_sqrt_d_flag():
    ids = torch.randint(0, 64, (3, 8))
    torch.manual_seed(0)
    legacy = _model(scale_embedding_by_sqrt_d=True)
    torch.manual_seed(0)
    modern = _model(embedding_scale="sqrt_d")
    with torch.no_grad():
        torch.testing.assert_close(modern(ids), legacy(ids), atol=0, rtol=0)


def test_embedding_scale_exponents_and_conflict():
    assert _config().embedding_scale_exponent is None
    assert _config(embedding_scale="sqrt_d").embedding_scale_exponent == 0.5
    assert _config(embedding_scale="linear").embedding_scale_exponent == 1.0
    assert _config(scale_embedding_by_sqrt_d=True).embedding_scale_exponent == 0.5
    with pytest.raises(ValueError):
        _config(scale_embedding_by_sqrt_d=True, embedding_scale="linear")
