"""Generate an answer from the base model or a base model + LoRA adapter.

Usage:
    python -m src.infer --config configs/gemma3-4b-qlora.json --adapter-dir outputs/gemma3-4b-qlora/adapter --prompt "How much is the Team plan?"
"""

import argparse

import torch
from peft import PeftModel

from src.common import SYSTEM_PROMPT, load_config
from src.model_utils import load_base_model, load_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference with an optional LoRA adapter.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter-dir", default=None, help="Omit to run the base model.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    cfg = load_config(args.config)
    tokenizer = load_tokenizer(args.adapter_dir or cfg.model_id)
    model = load_base_model(cfg)
    if args.adapter_dir:
        model = PeftModel.from_pretrained(model, args.adapter_dir)
    model.eval()

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": args.prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    answer = tokenizer.decode(output_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(answer.strip())


if __name__ == "__main__":
    main()
