"""Select the inference backend from settings."""

from __future__ import annotations

import logging

from .config import Settings, settings as default_settings
from .llama_server import LlamaServerEngine
from .transformers_engine import DEFAULT_FALLBACK_MODEL, TransformersEngine

log = logging.getLogger("graile.engine")


def build_engine(settings: Settings | None = None):
    config = settings or default_settings
    if config.backend == "transformers":
        model = config.model if "/" in config.model else DEFAULT_FALLBACK_MODEL
        return TransformersEngine(model_id=model, max_context_tokens=config.ctx)
    try:
        return LlamaServerEngine(config)
    except Exception as exc:
        log.warning("llama-server backend unavailable (%s); using transformers fallback", exc)
        return TransformersEngine(
            model_id=DEFAULT_FALLBACK_MODEL,
            max_context_tokens=min(config.ctx, 6144),
        )
