#!/bin/bash
# build-mg-gfx906.sh: engine-mg (Muse Glimmer 1.5 dense 30B, two-card split) for gfx906 (MI50 / Radeon VII).
# CUDA -> HIP through the scream-mi50 port's shim (src/gfx906/gfx906_compat.h, force-included; its forwarder headers
# cuda_runtime.h / cuda_fp16.h sit beside it) + the port-local mg_extra.h. Toolchain note: we build with the community
# TheRock gfx906 ROCm tree (point ROCM= at any ROCm >= 6.x that targets gfx906; our box uses a patched
# "core-10.0" build whose hipcc honours --offload-arch=gfx906).
# No cuBLAS/hipBLAS: engine-mg's default kernels are hand-written (cuBLAS only feeds the MG_PF_HALF=2/3 experiments,
# which stay off). No nvcc-only tools/sassfix.py step (NVIDIA register banks; gfx906 has no equivalent).
# Upstream build.sh's 30 GiB RAM guard is nvcc-specific and dropped; hipcc's mg.cu needs ~2-3 GB.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROCM=${ROCM:-/opt/rocm}
HIPCC=${HIPCC:-$ROCM/bin/hipcc}
B=${B:-$HERE/build-gfx906}
S=$HERE/src
[ -x "$HIPCC" ] || { echo "no $HIPCC (ROCM= override)"; exit 1; }
mkdir -p "$B"
# -ffp-contract=fast mirrors nvcc's default fmad (the HFMA2 chains mg relies on); no -ffast-math (bit-repro sums).
FLAGS="-x hip --offload-arch=gfx906 -std=c++17 -O3 -fno-fast-math -ffp-contract=fast -w -DNDEBUG \
       -I$S/gfx906 -I$S -include $S/gfx906/gfx906_compat.h -include $S/gfx906/mg_extra.h"
echo "== host objects"
"$HIPCC" -std=c++17 -O3 -DNDEBUG -I"$S" -c "$S/gguf_min.cpp" -o "$B/gguf_min.o"
"$HIPCC" -std=c++17 -O3 -DNDEBUG -I"$S" -c "$S/q4e_serve.cpp" -o "$B/q4e_serve.o"
echo "== device object (mg.cu, the whole engine)"
"$HIPCC" $FLAGS -c "$S/mg.cu" -o "$B/mg.o"
echo "== link"
"$HIPCC" --offload-arch=gfx906 "$B"/*.o -L"$ROCM/lib" -Wl,-rpath,"$ROCM/lib" -lamdhip64 -lpthread -ldl -o "$B/mg-gfx906"
peers=$(nm -D --undefined-only "$B/mg-gfx906" | grep -i peer || true)
[ -z "$peers" ] || echo "note: peer-access symbols present (runtime-gated; MG_XCHG=host forces the host ring): $(echo $peers | tr '\n' ' ')"
echo "== built $B/mg-gfx906"; sha256sum "$B/mg-gfx906"
