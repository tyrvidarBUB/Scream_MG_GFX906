// mg_extra.h (port-local, 24 Dec 2026): the few spellings engine-mg's sources use that the shared scream-mi50
// gfx906_compat.h (written for engine/ + engine-q4e) does not carry. Force-included after gfx906_compat.h.
// engine-mg is a sibling codebase (Megla123/Scream-P100 engine-mg, CUDA sm_60): it writes CUDA's `half` / `half2`
// type names beside __half/__half2, which HIP spells only with the underscores.
#pragma once
#include <hip/hip_fp16.h>

using half  = __half;
using half2 = __half2;
