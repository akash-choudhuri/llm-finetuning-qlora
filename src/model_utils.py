import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.common import FinetuneConfig


def load_tokenizer(model_id_or_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(cfg: FinetuneConfig):
    """Load the base causal LM, using 4-bit NF4 quantization (QLoRA) when a CUDA GPU is available."""
    if torch.cuda.is_available():
        quantization_config = None
        if cfg.load_in_4bit:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        return AutoModelForCausalLM.from_pretrained(
            cfg.model_id,
            quantization_config=quantization_config,
            dtype=torch.bfloat16,
            device_map="auto",
        )
    # CPU fallback (no quantization): only useful for smoke tests.
    return AutoModelForCausalLM.from_pretrained(cfg.model_id, dtype=torch.float32)
