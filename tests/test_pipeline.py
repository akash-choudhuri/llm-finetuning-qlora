import json
from pathlib import Path

import pytest

from src.common import load_config
from src.dummy_data import generate_examples, split_examples

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = sorted((ROOT / "configs").glob("*.json"))


def test_generated_examples_are_unique_chat_triples():
    examples = generate_examples(150, seed=7)
    questions = [e["messages"][1]["content"] for e in examples]
    assert len(examples) == 150
    assert len(set(questions)) == len(questions)
    for e in examples:
        assert [m["role"] for m in e["messages"]] == ["system", "user", "assistant"]


def test_generation_is_deterministic_for_a_seed():
    assert generate_examples(50, seed=1) == generate_examples(50, seed=1)


def test_split_keeps_all_examples_and_disjoint_validation_set():
    examples = generate_examples(100, seed=3)
    train, val = split_examples(examples, 0.1)
    assert len(train) + len(val) == 100
    assert len(val) == 10
    assert not {json.dumps(e) for e in train} & {json.dumps(e) for e in val}


@pytest.mark.parametrize("config_path", CONFIGS, ids=lambda p: p.name)
def test_shipped_configs_load(config_path):
    cfg = load_config(config_path)
    assert cfg.load_in_4bit is True
    assert cfg.model_id.startswith(("google/gemma-3", "meta-llama/Llama-3.1"))


def test_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"model_id": "x", "output_dir": "y", "typo_key": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="typo_key"):
        load_config(bad)
