"""Hardware detection, benchmarking and safe-configuration recommendation."""

from graile.hardware.detect import HardwareProfile, detect, load_profile, save_profile
from graile.hardware.benchmark import BenchmarkResult, run_benchmark
from graile.hardware.recommend import recommend_training

__all__ = [
    "HardwareProfile",
    "BenchmarkResult",
    "detect",
    "load_profile",
    "save_profile",
    "run_benchmark",
    "recommend_training",
]
