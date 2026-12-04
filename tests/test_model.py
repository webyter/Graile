"""Model construction, shapes, gradients and numerical behaviour."""

from __future__ import annotations

import torch

from graile.architecture.transformer import GraileLM, count_parameters
from graile.core.config import ModelConfig
from graile.core.presets import get_preset


def test_parameter_count_matches_config(tiny_config: ModelConfig):
    model = GraileLM(tiny_config)
    predicted = tiny_config.num_params().total
    assert count_parameters(model) == predicted
    assert model.count_params()["total"] == predicted


def test_presets_match_analytic_count():
    for name in ("mini-s", "mini"):
        config = get_preset(name)
        model = GraileLM(config)
        assert count_parameters(model) == config.num_params().total


def test_forward_shapes_and_loss(tiny_model: GraileLM, tiny_config: ModelConfig):
    x = torch.randint(1, 100, (2, 8))
    y = torch.randint(1, 100, (2, 8))
    logits, loss = tiny_model(x, targets=y)
    assert logits.shape == (2, 8, tiny_config.vocab_size)
    assert loss is not None and loss.ndim == 0
    assert torch.isfinite(loss)


def test_tied_embeddings_share_storage(tiny_model: GraileLM):
    assert tiny_model.lm_head.weight is tiny_model.tok_emb.embedding.weight


def test_untied_embeddings_are_separate(tiny_config: ModelConfig):
    config = ModelConfig.from_dict({**tiny_config.to_dict(), "tie_embeddings": False})
    model = GraileLM(config)
    assert model.lm_head.weight is not model.tok_emb.embedding.weight
    untied = config.num_params().total
    assert count_parameters(model) == untied
    assert untied > tiny_config.num_params().total


def test_gradients_flow_to_every_block(tiny_config: ModelConfig):
    model = GraileLM(tiny_config).train()
    x = torch.randint(1, 100, (1, 6))
    _, loss = model(x, targets=x)
    loss.backward()
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        assert param.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(param.grad).all(), f"{name} has a non-finite gradient"


def test_deep_stack_stays_finite():
    config = ModelConfig(
        vocab_size=1024, d_model=64, n_layers=12, n_heads=4, n_kv_heads=2, d_ff=128, max_seq_len=32
    )
    model = GraileLM(config).eval()
    x = torch.randint(1, 1000, (1, 32))
    with torch.no_grad():
        logits, _ = model(x)
    assert torch.isfinite(logits).all()
    assert logits.abs().max() < 100, "initialisation should not produce huge logits"


def test_ignore_index_is_respected(tiny_model: GraileLM):
    x = torch.randint(1, 100, (1, 5))
    masked = x.clone()
    masked[:, 2:] = -100
    _, loss = tiny_model(x, targets=masked)
    assert torch.isfinite(loss)


def test_sequence_length_is_enforced(tiny_model: GraileLM, tiny_config: ModelConfig):
    import pytest

    too_long = torch.randint(1, 100, (1, tiny_config.max_seq_len + 1))
    with pytest.raises(ValueError):
        tiny_model(too_long)


def test_last_logits_only(tiny_model: GraileLM):
    x = torch.randint(1, 100, (1, 7))
    logits, loss = tiny_model(x, last_logits_only=True)
    assert logits.shape == (1, 1, tiny_model.config.vocab_size)
    assert loss is None


def test_gradient_checkpointing_path_runs(tiny_config: ModelConfig):
    model = GraileLM(tiny_config).train()
    model.gradient_checkpointing_enable()
    x = torch.randint(1, 100, (1, 5))
    _, loss = model(x, targets=x)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())
    model.gradient_checkpointing_disable()


def test_sliding_window_config_builds():
    config = ModelConfig(
        vocab_size=512,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        max_seq_len=32,
        sliding_window=8,
    )
    model = GraileLM(config).eval()
    x = torch.randint(1, 100, (1, 16))
    with torch.no_grad():
        logits, _ = model(x)
    assert torch.isfinite(logits).all()
