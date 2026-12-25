#!/bin/bash
# run-example.sh — reference launcher for the tuned gfx906 config (numbers: BENCHMARKS.md).
# Adjust the four paths at the top for your box; models come from HuggingFace (see README links).
set -euo pipefail
M=${M:-$HOME/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf}
D=${D:-$HOME/models/dflash-Muse-Glimmer-1.5-30B-MGmix.gguf}    # converter recipe: BENCHMARKS.md
ROCM=${ROCM:-/opt/rocm}                                        # any ROCm whose hipcc targets gfx906
BIN=${BIN:-$(dirname "$0")/build-gfx906/mg-gfx906}
CTX=${CTX:-4096}

# Two gfx906 cards by KFD index (rocm-smi --showindex); on a box with a production card, pick
# indices that skip it — the engine addresses exactly HIP_VISIBLE_DEVICES and no others.
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:?set HIP_VISIBLE_DEVICES=<idxA>,<idxB>}
export LD_LIBRARY_PATH="$ROCM/lib"
unset HSA_OVERRIDE_GFX_VERSION ROCR_VISIBLE_DEVICES 2>/dev/null || true
ulimit -c 0

# --- tuned config, measured 24 Dec 2026 on Radeon VII + MI50 16 GB -------------------------
export MG_FA=1 MG_CHUNK=2048 MG_WATTN=0 MG_XDMA=0    # bit-exact: pp 403 / tg 60 (defaults 308/52ish)
# export MG_X16=1     # opt-in f16 exchange wire: pp 450, decode untouched, LOSSY reading — see BENCHMARKS.md
export MG_PARK_MIB=0 MG_SNAPS=0 MG_EMB_RAM=1         # port notes: no idle parks, snapshots off, embedding in RAM

DR=()
[ -f "$D" ] && [ "${NODEDRAFT:-0}" = 0 ] && DR=(--drafter "$D")
# T = raw int32 token ids file (e.g. from llama-tokenize); the engine prints "tokens: ..." + tok/s.
exec "$BIN" --model "$M" "${DR[@]}" --tokens "${T:?T=/path/to/prompt.bin}" --gen "${GEN:-256}" --ctx "$CTX"
