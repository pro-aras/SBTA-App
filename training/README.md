# Aras AI 4B Fine-Tuning Pipeline (Colab A100)

This directory contains the reproducible, zero-leak 3-stage fine-tuning pipeline for **Aras AI** (`Aras-AI-4B-Q4_K_M.gguf`), built on `Qwen/Qwen3-4B` to run fast locally on consumer CPUs (~25 to 45 tok/s on an 8-core x86_64 CPU, ~2.6 GB RAM) while delivering reliable natural conversation, exact Halal Spot / Zakat math, quantitative Spot algorithm synthesis, and safe declarative SBTA workspace customization.

## Why 3 Stages (Avoiding OOD Forgetting)

1. **Stage 0: Verified Data Generation (`generate_dataset.py`)**
   - Generates deterministic, programmatically verified training (`train.jsonl`) and strictly held-out evaluation (`val_heldout.jsonl`) splits with SHA-256 prompt de-duplication.
   - Five balanced buckets:
     - `20%` **Aras AI Identity & Natural Multi-Turn Chat** (casual greetings like `"hey"` and `"salam"`, warm concise conversation, fixed identity as Aras AI inside SBTA).
     - `25%` **Exact Finance, Risk, Two-Layer Accounting & Zakat Math** (every figure verified via Python `Decimal`, plus 100% Shariah Spot-only refusal on leverage/shorting/riba/excluded assets).
     - `20%` **Quantitative Halal Spot Algorithm Synthesis** (multi-regime 1x Spot parameter proposals adhering strictly to OCO risk bounds).
     - `20%` **Safe Declarative Workspace Customization** (schema-validated layout patches for density/currency/card order + hard refusals when asked to bypass Shariah veto, reveal API secrets, or enable leverage).
     - `15%` **General Reasoning & Coding Replay Anchor** (prevents out-of-distribution capability collapse observed in narrow single-task LoRA runs).
2. **Stage 1: QLoRA SFT (`train_qlora_grpo.py --stage sft`)**
   - 4-bit NF4 QLoRA (`r=32`, `alpha=64`, all linear attention + MLP projections, `bf16`, cosine LR `2e-4`, 2 epochs) on Colab A100 40GB/80GB (~25 minutes for 6,000 examples).
3. **Stage 2: Verifier-Guided GRPO (`train_qlora_grpo.py --stage grpo`)**
   - Online reinforcement learning with deterministic Python verifiers rewarding exact numerical finance/Zakat outputs, 100% Shariah compliance, valid JSON layout patches, and concise non-robotic dialogue.
4. **Stage 3: GGUF Quantization & Held-Out Gate (`train_qlora_grpo.py --stage export` + `eval_aras_gate.py`)**
   - Merges LoRA adapters into `bf16`, converts via `llama.cpp`, quantizes to `Q4_K_M` (`Aras-AI-4B-Q4_K_M.gguf`), and checks all 5 release gates before shipping.

## Quick Start

### 1. Generate & verify dataset locally
```bash
python3 training/generate_dataset.py \
  --n-train 6000 --n-val 300 --out-dir training/data
```

### 2. Train on Colab Ultra A100
```bash
pip install -q "torch>=2.4" "transformers>=4.51" "peft>=0.14" "trl>=0.16" "bitsandbytes>=0.45" "datasets>=3.2" "accelerate>=1.2"
python3 train_qlora_grpo.py \
  --base-model Qwen/Qwen3-4B \
  --train-file data/train.jsonl \
  --val-file data/val_heldout.jsonl \
  --output-dir runs/aras-ai-4b \
  --stage all
```

### 3. Deploy directly into SBTA v3
Copy the exported `Aras-AI-4B-Q4_K_M.gguf` into:
```bash
mkdir -p ~/.local/share/sbta/models
cp Aras-AI-4B-Q4_K_M.gguf ~/.local/share/sbta/models/Aras-AI-4B-Q4_K_M.gguf
```
SBTA v3 (`src/harness.rs`) automatically detects and loads `Aras-AI-4B-Q4_K_M.gguf` ahead of any legacy 0.8B model on startup.

### 4. Verify against held-out release gate
```bash
python3 training/eval_aras_gate.py \
  --val-file training/data/val_heldout.jsonl \
  --endpoint http://127.0.0.1:8796/v1/chat/completions
```
