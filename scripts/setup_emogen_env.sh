#!/usr/bin/env bash
# scripts/setup_emogen_env.sh -- the separate Python env (./env-emogen, Python 3.12) that GENERATES the
# emotion predictor dataset with a Qwen3 LLM (notebooks/07). The project env pins transformers 4.30,
# far too old for Qwen3 and vLLM, so generation gets its own env (same pattern as ./env-tts).
#
#   bash scripts/setup_emogen_env.sh                 vLLM 0.10.2 (fast); falls back to HF transformers
#   EMOGEN_BACKEND=hf bash scripts/setup_emogen_env.sh   HF transformers only (slower, fewer moving parts)
#
# Idempotent: a working env is kept. Writes the usable backend to ./env-emogen/.backend (vllm|hf).
# Needs Miniforge from scripts/setup_env.sh. Training and the avatar service do NOT use this env.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/env.sh"
MF="$ROOT/.miniforge"; GENV="${EMOGEN_ENV:-$ROOT/env-emogen}"
WANT="${EMOGEN_BACKEND:-auto}"
export PIP_CACHE_DIR="$ROOT/.cache/pip" CONDA_PKGS_DIRS="$ROOT/.cache/conda-pkgs"
log(){ printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die(){ printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }
[ -x "$MF/bin/conda" ] || die "Miniforge missing: run scripts/setup_env.sh first"
GP="$GENV/bin/python"
CHECK_VLLM='import torch, vllm, transformers; assert torch.cuda.is_available(), "no CUDA"; print("    vllm", vllm.__version__, "| torch", torch.__version__, "| transformers", transformers.__version__, "|", torch.cuda.device_count(), "GPU(s)")'
CHECK_HF='import torch, transformers, accelerate; assert torch.cuda.is_available(), "no CUDA"; print("    torch", torch.__version__, "| transformers", transformers.__version__, "|", torch.cuda.device_count(), "GPU(s)")'

log "1/3  generation env -> $GENV (backend wanted: $WANT)"
if [ ! -x "$GP" ]; then
  "$MF/bin/conda" create -y -q -p "$GENV" python=3.12 pip > "$LOG_DIR/env_emogen_create.log" 2>&1 \
    || { tail -20 "$LOG_DIR/env_emogen_create.log"; die "conda create failed"; }
  "$GP" -m pip install -q --upgrade pip
fi
"$GP" -m pip install -q "huggingface_hub[hf_transfer]" numpy > /dev/null 2>&1 || die "pip install huggingface_hub failed"

BACKEND=""
if [ "$WANT" != "hf" ]; then
  if ! "$GP" -c "$CHECK_VLLM" 2>/dev/null; then
    log "2/3  installing vLLM 0.10.2 (pulls torch 2.8.0 + CUDA 12.8 wheels; a few minutes)"
    "$GP" -m pip install -q "vllm==0.10.2" > "$LOG_DIR/env_emogen_vllm.log" 2>&1 \
      || { tail -15 "$LOG_DIR/env_emogen_vllm.log"; echo "    vLLM install failed (log $LOG_DIR/env_emogen_vllm.log)"; }
  fi
  if "$GP" -c "$CHECK_VLLM"; then BACKEND=vllm; fi
fi
if [ -z "$BACKEND" ]; then
  [ "$WANT" = "vllm" ] && die "vLLM is not usable in $GENV (see $LOG_DIR/env_emogen_vllm.log)"
  log "2/3  HF transformers backend"
  if ! "$GP" -c "$CHECK_HF" 2>/dev/null; then
    "$GP" -c 'import torch' 2>/dev/null || "$GP" -m pip install -q --index-url https://download.pytorch.org/whl/cu128 \
      torch==2.8.0 > "$LOG_DIR/env_emogen_hf.log" 2>&1 || die "torch install failed"
    "$GP" -m pip install -q "transformers>=4.55.2,<4.58" "accelerate>=1.0" >> "$LOG_DIR/env_emogen_hf.log" 2>&1 \
      || die "transformers install failed (log $LOG_DIR/env_emogen_hf.log)"
  fi
  "$GP" -c "$CHECK_HF" || die "the HF backend is not usable in $GENV"
  BACKEND=hf
fi
echo "$BACKEND" > "$GENV/.backend"

log "3/3  generator import check"
PYTHONPATH="$ROOT/src/niloys" "$GP" -c 'import qwen_avatar.emo_pred_data as d; print("    emo_pred_data OK:", len(d.DOMAINS), "domains,", len(d.PERSONAS), "personas")' \
  || die "qwen_avatar.emo_pred_data does not import in $GENV"
echo "EMOGEN_ENV $GENV backend=$BACKEND"
