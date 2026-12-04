"""Evaluation: held-out loss, repetition, memorisation, and generation samples.

Every number in a report is computed from a model and a fixed held-out shard in
this process. Reports are versioned JSON files under ``benchmarks/``; nothing is
copied from a paper or estimated.
"""

from graile.evaluation.runner import EvalReport, evaluate_model, load_report

__all__ = ["EvalReport", "evaluate_model", "load_report"]
