from pathlib import Path

from graile.core.config import load_experiment


def test_student_candidate_config_matches_five_million_budget():
    config = load_experiment(Path(__file__).parents[1] / "configs" / "student-5m.yaml")

    assert config["model"].vocab_size == 4096
    assert config["model"].max_seq_len == 1024
    assert config["model"].num_params().total == 4_983_552
    assert config["tokenizer"].vocab_size == config["model"].vocab_size
