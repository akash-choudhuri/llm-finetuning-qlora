# LLM Fine-Tuning (QLoRA): Gemma 3 4B and Llama 3.1 8B

Supervised fine-tuning of two open-weight chat models on a synthetic customer-support dataset for a fictional product, "Zephyr Cloud". Training uses QLoRA: the base model is loaded in 4-bit NF4 and only small LoRA adapters are trained.

| Config | Base model | Approx. params |
|---|---|---|
| `configs/gemma3-4b-qlora.json` | `google/gemma-3-4b-it` | 4B |
| `configs/llama31-8b-qlora.json` | `meta-llama/Llama-3.1-8B-Instruct` | 8B |

## Layout

```
configs/      Per-model hyperparameters (LoRA rank, LR, batch size, etc.)
src/common.py        Config dataclass, loader, system prompt
src/model_utils.py   4-bit model and tokenizer loading
src/dummy_data.py    Generates synthetic chat data (train/val JSONL)
src/train.py         QLoRA SFT with TRL's SFTTrainer (loss on the assistant reply only)
src/infer.py         Generate answers from the base model or base + adapter
tests/               Tests for data generation and config loading
```

## Setup

Requires Python 3.10+ and an NVIDIA GPU with CUDA for training. The 8B model needs roughly 12-16 GB of VRAM in QLoRA mode with the default batch size; the 4B model fits in about 8-10 GB.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Both base models are gated on Hugging Face. Accept each model's license on its model page, then log in:

```powershell
huggingface-cli login
```

## Run

```powershell
# 1. Generate dummy data (writes data/train.jsonl and data/val.jsonl)
python -m src.dummy_data --num-examples 150

# 2. Fine-tune
python -m src.train --config configs/gemma3-4b-qlora.json
python -m src.train --config configs/llama31-8b-qlora.json

# 3. Ask the tuned model a question
python -m src.infer --config configs/gemma3-4b-qlora.json `
    --adapter-dir outputs/gemma3-4b-qlora/adapter `
    --prompt "How much does the Team plan cost?"

# Compare with the untuned base model (omit --adapter-dir)
python -m src.infer --config configs/gemma3-4b-qlora.json --prompt "How much does the Team plan cost?"
```

Adapters, checkpoints, and a copy of the config are written to `outputs/<run>/`.

## Tests

```powershell
pytest
```

The tests cover the data generator and config loader. They do not need a GPU or model downloads.

## Notes

- The dataset is synthetic and small (about 150 examples). The templates produce roughly 190 unique questions, so `--num-examples` above that returns fewer. Use real domain data for a production model.
- Training uses 3 epochs and selects the checkpoint with the lowest validation loss.
- Training requires a CUDA GPU. The 4B and 8B configs are not practical on CPU, so use a local NVIDIA GPU or a cloud GPU.
