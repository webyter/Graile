"""The GraileLM decoder-only transformer.

A pre-norm stack of ``n_layers`` blocks, each holding causal attention and a
SwiGLU feed-forward, with a final RMSNorm before the (optionally tied) LM head.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from graile.architecture.attention import CausalSelfAttention
from graile.architecture.embeddings import TokenEmbedding
from graile.architecture.kv_cache import KVCache
from graile.architecture.rmsnorm import RMSNorm
from graile.architecture.swiglu import SwiGLU
from graile.core.config import ModelConfig, ParamReport


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.gradient_checkpointing = False
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.mlp_norm = RMSNorm(config.d_model, config.norm_eps)
        self.mlp = SwiGLU(config.d_model, config.resolved_d_ff, config.dropout)

    def _run(self, x, kv_cache, start_pos, attention_mask):
        x = x + self.attn(
            self.attn_norm(x),
            kv_cache=kv_cache,
            layer_idx=self.layer_idx,
            start_pos=start_pos,
            attention_mask=attention_mask,
        )
        return x + self.mlp(self.mlp_norm(x))

    def forward(self, x, kv_cache=None, start_pos=0, attention_mask=None):
        if self.gradient_checkpointing and self.training:
            # Checkpointing recomputes activations instead of storing them.
            return checkpoint(
                self._run,
                x,
                kv_cache,
                start_pos,
                attention_mask,
                use_reentrant=False,
            )
        return self._run(x, kv_cache, start_pos, attention_mask)


class GraileLM(nn.Module):
    """Decoder-only language model trained with next-token prediction."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False

        self.tok_emb = TokenEmbedding(config.vocab_size, config.d_model, config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.embedding.weight

        self.apply(self._init_weights)
        self._init_residual_scaling()

    # -- initialisation -----------------------------------------------------
    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _init_residual_scaling(self) -> None:
        """Scale residual writers by 1/sqrt(2 * n_layers) for a stable start.

        Attention output projections and the FFN down projection both add into
        the residual stream; without this the activation variance grows with
        depth and the first steps overshoot.
        """
        scaled = self.config.init_std / math.sqrt(2 * max(1, self.config.n_layers))
        for module in self.modules():
            if isinstance(module, nn.Linear) and getattr(module, "_graile_residual", False):
                nn.init.normal_(module.weight, mean=0.0, std=scaled)

    # -- execution ----------------------------------------------------------
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int = 0,
        attention_mask: torch.Tensor | None = None,
        loss_ignore_index: int = -100,
        last_logits_only: bool = False,
    ):
        """Run the model.

        With ``kv_cache`` supplied, the cache is written and advanced by this
        call; ``start_pos`` must equal the cache length before the call.
        ``targets`` has the same shape as ``idx`` and produces the mean
        next-token cross-entropy, ignoring ``loss_ignore_index`` positions.
        """
        batch, seq = idx.shape
        if seq + start_pos > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {seq} at position {start_pos} exceeds "
                f"max_seq_len {self.config.max_seq_len}"
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets must have the same shape as idx")
        if kv_cache is not None and kv_cache.length != start_pos:
            raise ValueError(
                f"start_pos {start_pos} does not match KV cache length {kv_cache.length}"
            )
        if last_logits_only and targets is not None:
            raise ValueError("cannot compute a loss for last-token logits only")

        x = self.tok_emb(idx)
        for block in self.blocks:
            x = block(
                x,
                kv_cache=kv_cache,
                start_pos=start_pos,
                attention_mask=attention_mask,
            )
        x = self.norm(x)
        if kv_cache is not None:
            kv_cache.advance(seq)
        if last_logits_only:
            x = x[:, -1:, :]
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.float().view(-1, self.config.vocab_size),
                targets.reshape(-1),
                ignore_index=loss_ignore_index,
                reduction="mean",
            )
        return logits, loss

    # -- helpers ------------------------------------------------------------
    def gradient_checkpointing_enable(self) -> None:
        self.gradient_checkpointing = True
        for block in self.blocks:
            block.gradient_checkpointing = True

    def gradient_checkpointing_disable(self) -> None:
        self.gradient_checkpointing = False
        for block in self.blocks:
            block.gradient_checkpointing = False

    def count_params(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        embedded = self.tok_emb.embedding.weight.numel()
        if not self.config.tie_embeddings:
            embedded += self.lm_head.weight.numel()
        return {"total": total, "non_embedding": total - embedded, "embedding": embedded}

    def param_report(self) -> ParamReport:
        report = self.config.num_params()
        actual = self.count_params()
        if actual["total"] != report.total:
            raise AssertionError(
                f"parameter accounting mismatch: built {actual['total']}, "
                f"config predicted {report.total}"
            )
        return report

    def kv_cache(self, batch_size: int = 1, device=None, dtype=None) -> KVCache:
        return KVCache(
            n_layers=self.config.n_layers,
            n_kv_heads=self.config.n_kv_heads,
            head_dim=self.config.head_dim,
            max_seq_len=self.config.max_seq_len,
            batch_size=batch_size,
            device=device,
            dtype=dtype if dtype is not None else torch.float32,
        )

    def extra_repr(self) -> str:
        cfg = self.config
        return (
            f"layers={cfg.n_layers}, d_model={cfg.d_model}, heads={cfg.n_heads}, "
            f"kv_heads={cfg.n_kv_heads}, d_ff={cfg.resolved_d_ff}, "
            f"vocab={cfg.vocab_size}, ctx={cfg.max_seq_len}"
        )


def count_parameters(model: nn.Module) -> int:
    """Total number of trainable scalar parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
