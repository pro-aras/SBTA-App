#!/usr/bin/env bash
set -euo pipefail

SESSION_NAME="${1:-aras-ai-4b}"
GPU_TYPE="${2:-A100}"
BASE_MODEL="${3:-Qwen/Qwen3-4B}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT_LOCAL="${SCRIPT_DIR}/runs/aras-ai-4b"
mkdir -p "${OUT_LOCAL}"

COLAB_BIN="${COLAB_BIN:-$(command -v colab || echo colab)}"
if ! command -v "${COLAB_BIN}" >/dev/null 2>&1 && [ ! -x "${COLAB_BIN}" ]; then
  echo "ERROR: colab CLI binary not found (set COLAB_BIN or install colab on PATH)" >&2
  exit 1
fi

python3 -m py_compile "${SCRIPT_DIR}/train_qlora_grpo.py" "${SCRIPT_DIR}/eval_aras_gate.py"

echo "[1/7] Provisioning Colab Ultra ${GPU_TYPE} VM (${SESSION_NAME})..."
export COLAB_CLI_RETRIES=4
export COLAB_CLI_RETRY_BACKOFF=15
if ! "${COLAB_BIN}" --auth=oauth2 new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}" --high-mem; then
  echo "Retrying standard ${GPU_TYPE} without --high-mem..."
  if ! "${COLAB_BIN}" --auth=oauth2 new -s "${SESSION_NAME}" --gpu "${GPU_TYPE}"; then
    echo "Falling back to L4 GPU with --high-mem..."
    "${COLAB_BIN}" --auth=oauth2 new -s "${SESSION_NAME}" --gpu L4 --high-mem
  fi
fi

cleanup() {
  echo "[7/7] Releasing Colab VM ${SESSION_NAME}..."
  "${COLAB_BIN}" --auth=oauth2 stop -s "${SESSION_NAME}" || true
}
trap cleanup EXIT

echo "[2/7] Inspecting GPU & installing pure-BF16 LoRA/GRPO dependencies..."
"${COLAB_BIN}" --auth=oauth2 exec --timeout 600 -s "${SESSION_NAME}" <<'PYEOF'
import subprocess, sys, torch
print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), flush=True)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), flush=True)
pkgs = [
    "transformers>=4.51.0",
    "peft>=0.14.0",
    "trl>=0.16.0",
    "datasets>=3.2.0",
    "accelerate>=1.2.0",
    "sentencepiece",
    "protobuf",
    "gguf",
]
proc = subprocess.Popen([sys.executable, "-m", "pip", "install", "-U"] + pkgs, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    if any(k in line for k in ("Collecting", "Installing", "Successfully", "Requirement already", "ERROR")):
        print(line, end="", flush=True)
assert proc.wait() == 0, "pip install failed"
import transformers, peft, trl
print("Installed transformers:", transformers.__version__, "peft:", peft.__version__, "trl:", trl.__version__, flush=True)
PYEOF

echo "[3/7] Uploading training scripts and zero-leak v2 dataset (7500 train / 400 val)..."
"${COLAB_BIN}" --auth=oauth2 exec --timeout 120 -s "${SESSION_NAME}" <<'PYEOF'
import os
os.makedirs("/content/aras/data", exist_ok=True)
PYEOF
"${COLAB_BIN}" --auth=oauth2 upload -s "${SESSION_NAME}" "${SCRIPT_DIR}/train_qlora_grpo.py" "/content/aras/train_qlora_grpo.py"
"${COLAB_BIN}" --auth=oauth2 upload -s "${SESSION_NAME}" "${SCRIPT_DIR}/data/train.jsonl" "/content/aras/data/train.jsonl"
"${COLAB_BIN}" --auth=oauth2 upload -s "${SESSION_NAME}" "${SCRIPT_DIR}/data/val_heldout.jsonl" "/content/aras/data/val_heldout.jsonl"

echo "[4/7] Cloning & building llama.cpp llama-quantize on Colab CPU..."
"${COLAB_BIN}" --auth=oauth2 exec --timeout 600 -s "${SESSION_NAME}" <<'PYEOF'
import os, subprocess
def run_stream(cmd):
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    assert p.wait() == 0, f"failed: {cmd}"

if not os.path.isdir("/content/llama.cpp"):
    run_stream(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", "/content/llama.cpp"])
run_stream(["cmake", "-S", "/content/llama.cpp", "-B", "/content/llama.cpp/build", "-DGGML_CUDA=OFF", "-DLLAMA_CURL=OFF"])
run_stream(["cmake", "--build", "/content/llama.cpp/build", "--target", "llama-quantize", "-j"])
assert os.path.isfile("/content/llama.cpp/build/bin/llama-quantize"), "llama-quantize build missing!"
print("llama-quantize built OK", flush=True)
PYEOF

echo "[5/7] Running Stage 1 BF16 LoRA SFT -> Stage 2 Verifier GRPO -> 400-Example GPU Eval -> Q4_K_M GGUF Export..."
"${COLAB_BIN}" --auth=oauth2 exec --timeout 2400 -s "${SESSION_NAME}" <<PYEOF
import os, subprocess, sys
cmd = [
    sys.executable, "-u", "/content/aras/train_qlora_grpo.py",
    "--base-model", "${BASE_MODEL}",
    "--train-file", "/content/aras/data/train.jsonl",
    "--val-file", "/content/aras/data/val_heldout.jsonl",
    "--output-dir", "/content/aras/out",
    "--stage", "all",
    "--epochs", "2",
    "--batch-size", "16",
    "--grpo-samples", "256",
    "--llama-cpp-dir", "/content/llama.cpp",
    "--eval-gpu",
]
print("Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise SystemExit(f"Training failed with exit code {ret}")
subprocess.run(["tar", "-czf", "/content/aras/out/stage2_grpo_lora.tar.gz", "-C", "/content/aras/out", "stage2_grpo_lora"], check=True)
for f in ("Aras-AI-4B-Q4_K_M.gguf", "heldout_eval_report.json", "stage2_grpo_lora.tar.gz"):
    p = f"/content/aras/out/{f}"
    print(f, "exists=", os.path.isfile(p), "bytes=", os.path.getsize(p) if os.path.isfile(p) else 0, flush=True)
PYEOF

echo "[6/7] Downloading Aras-AI-4B-Q4_K_M.gguf, held-out report, and GRPO LoRA backup..."
"${COLAB_BIN}" --auth=oauth2 download -s "${SESSION_NAME}" "/content/aras/out/heldout_eval_report.json" "${OUT_LOCAL}/heldout_eval_report.json"
"${COLAB_BIN}" --auth=oauth2 download -s "${SESSION_NAME}" "/content/aras/out/stage2_grpo_lora.tar.gz" "${OUT_LOCAL}/stage2_grpo_lora.tar.gz"
"${COLAB_BIN}" --auth=oauth2 download -s "${SESSION_NAME}" "/content/aras/out/Aras-AI-4B-Q4_K_M.gguf" "${OUT_LOCAL}/Aras-AI-4B-Q4_K_M.gguf"

ls -lh "${OUT_LOCAL}"
echo "COLAB A100 TRAINING & EXPORT COMPLETE!"
