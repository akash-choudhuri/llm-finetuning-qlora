import json
from dataclasses import dataclass, field, fields
from pathlib import Path

SYSTEM_PROMPT = (
    "You are the support assistant for Zephyr Cloud. Answer accurately about Zephyr Cloud "
    "plans, billing, and features, and politely decline unrelated requests."
)

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class FinetuneConfig:
    model_id: str
    output_dir: str
    max_seq_length: int = 1024
    load_in_4bit: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    learning_rate: float = 2e-4
    num_train_epochs: float = 3
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    seed: int = 42


def load_config(path: str | Path) -> FinetuneConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    known = {f.name for f in fields(FinetuneConfig)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
    return FinetuneConfig(**data)
