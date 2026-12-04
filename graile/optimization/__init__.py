"""Inference optimisations, each measured against the eager baseline."""

from graile.optimization.quantize import (
    dynamic_int8,
    evaluate_quantization,
)

__all__ = ["dynamic_int8", "evaluate_quantization"]
