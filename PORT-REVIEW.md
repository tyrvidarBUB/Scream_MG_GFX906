# engine-mg -> gfx906: review and port record (2026-12-24)

Task (user): take the Scream-P100 engine family's **engine-mg** (Muse Glimmer 1.5 30B on two
Tesla P100, CUDA sm_60) and its MI-Scream sibling story, and get **Muse-Glimmer-1.5-30B-UD-Q4_K_XL**
running on this box's two 16 GB gfx906 cards (Radeon VII + Instinct MI50 16 GB).

## 1. What the sources are

* `Megla123/Scream-P100` `engine-mg/` — from-scratch CUDA engine (written 2026-12-20, updated to
  2026-12-24 upstream): dense 28B Muse Glimmer, Q4_K native, every layer split across two cards
  (16/32 query heads + 1 KV head, half FFN hidden, half vocab, half drafter per card), partials
  meeting after Wo and Wdown. HFMA2/f16 kernels (`k_lr` decode, `k_gemm3` prefill, `k_fa2`/`k_wattn`
  attention), DFlash-2 drafter, 1M context, OpenAI server. P100 pair: 85-94 tok/s decode with the
  drafter, 52 without, 433-486 tok/s reading.
* `ken2425pm/mi-scream` — the HIP port of the same lineage's **MoE** engine (Qwen4/Flash-Next),
  gfx900; its README lists gfx906 as "planned" and it does **not** carry engine-mg.
* **`Code-of-the-Geeks/scream-mi50`** (found by research 24 Dec) — the gfx906 HIP port of the MoE
  engine on an MI50: Qwen4 UD-Q4_K_XL 82 tok/s on one 32 GB card, 142 on 2x16 GB, with a
  general **`FNX_GFX906` compat shim** (`engine/src/gfx906/gfx906_compat.h`): cuda*->hip*, warp32
  semantics pinned on wave64, `__dp4a` -> native `v_dot4_i32_i8`, `__ldg` -> plain loads, logical
  -> physical device maps, host-ring exchange. It does **not** include engine-mg either.
* Our prior ruling (private notes): the *Strata* glimmer15 INT8 engine port to gfx906 was ruled
  out 24 Dec (prefill 38x slow). That decision was about a different engine; the Scream/mg route
  is separate and is this record. llama.cpp (stock + furnace fork) remains the simple single-VII route
  (pp ~257-267, tg 25-34).

## 2. Why engine-mg ports cleanly to gfx906

Audit of all 9.3k lines (`src/*.{cu,cuh}`):

* No inline PTX, no mma/wmma/cp.async, no cooperative launch, no `__nanosleep`, no
  `__ballot`/`__match_any` in the engine kernels. 43 `__shfl_xor_sync` sites, **all with xor
  offsets <= 16** (a 5-step butterfly over 32 lanes) -> xor < 32 never crosses the 32-lane
  boundary of a wave64, and the shim pins width=32 for up/down/idx anyway. One `__syncwarp`
  (no-op'd). Block sizes are multiples of 64.
* f16 math is CUDA intrinsics (`__hfma2`, `half2`, `__hadd2`) — HIP provides all; the
  subnormal-encoding trick (q*2^-24 nibble pairs) relies on f16 denormals, supported on GCN5.
* All shared memory <= ~43.7 KB static/dynamic with **no** `MaxDynamicSharedMemorySize` opt-in
  anywhere -> under gfx906's 64 KB LDS (the 87 KB-tile crash that killed that Strata attempt cannot occur here).
* Cross-card exchange: engine-mg already ships `MG_XCHG=host` (mapped pinned host, NaN-sentinel
  `k_joinp` handshake) and probes P2P at startup; on this PCIe box it falls back by itself
  ("mg: exchange through mapped host memory" — observed). This is exactly the mi-scream
  FNX_HOSTRING pattern, which is proven on 2x16 GB GCN by mi-scream and scream-mi50.
* cuBLAS is linked only for the `MG_PF_HALF=2/3` HGEMM experiment that their own README measured
  *slower* than the hand kernels — compile-out in the port (throw with a message).
* `tools/sassfix.py` (NVIDIA register-bank patcher) and `mg_power.hpp` (nvidia-smi power
  ramping) are CUDA-host-side only; not used by the HIP build (MG_READ_POWER stays unset).
* Model file: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` = 418 Q4_K + 313 F32 tensors — satisfies
  engine-mg's strict loader (weight matrices must be exactly Q4_K, norms F32) with **no
  conversion and no loader patch** (contrast the BF16-embedding loader problem that killed the Strata gfx906 attempt).

## 3. The port (this repo)

* `src/` = engine-mg @ scream-p100 clone; `src/gfx906/` = scream-mi50's shim + forwarders
  (`cuda_runtime.h`/`cuda_fp16.h` intercepts) + port-local `mg_extra.h` (two lines:
  `using half=__half; using half2=__half2;`).
* `build-mg-gfx906.sh` = one TU: gguf_min.o + q4e_serve.o + mg.cu compiled
  `hipcc -x hip --offload-arch=gfx906 -O3 -fno-fast-math -ffp-contract=fast
  -include gfx906_compat.h -include mg_extra.h`, link `-lamdhip64` (no hipBLAS). Toolchain:
  a community patched TheRock ROCm 10.0 tree (the gfx906 lane of this box).
* One source edit: `mg_pf.cuh` `gemm_half()` body under `#ifndef FNX_GFX906` + throw.
* First compile: 2 errors (both the HGEMM block). After that: **clean build**.
  `build-gfx906/mg-gfx906` sha256 `6b3b8daa...3026f` (superseded by the `MG_X16` build
  `04de6d78...b107e`, which passes the same gate identically — the X16 code is dead unless
  `MG_X16=1`).

## 4. Bring-up + gates (cards: HIP 1 = MI50-16 `0d:00.0`, HIP 2 = VII `08:00.0`, detected by the
a KFD-topology card-mapping helper; `HIP_VISIBLE_DEVICES="1,2"`; the third (32 GB) MI50 running production serving
untouched)

* Load: 7.34 GiB/card, 27.1 s, exchange = mapped host memory. CLI: `--model UD-Q4_K_XL.gguf
  --tokens prompt.bin --gen N --ctx N` — runs out of the box.
* **Correctness gate: PASSED.** Greedy 24 tokens on a 20-token prompt (BOS included) are
  **byte-identical** to llama.cpp (stock gfx906 v1.2.0 `llama-server -ngl 0`, CPU, temp 0,
  same file): ` ```python\ndef merge_sorted_lists(list1, list2):\n merged = []\n i = j = 0 `.
* First perf (indicative, no cool-down protocol yet; ctx 4096, chunk 1024, no drafter):
  | metric | mg-gfx906 (VII+MI50-16) | engine-mg on 2xP100 @125 W | llama.cpp 1xVII |
  |---|---|---|---|
  | decode (tg 512, x3) | **57.4-58.8 tok/s** | 52 | 31.5 |
  | prefill (pp ~1.9k) | **307.8-308.2 tok/s** | 433 @3.6k | 257-267 @pp2048 |
* Bandwidth note (corrected 24 Dec — the original here is retracted; see BANDWIDTH-CHECKS.md):
  measured read-stream ceilings are MI50-16 **843** / VII **892** GB/s, so the cards are
  symmetric, and plain decode's 464 GB/s/card is ~55 % of the read ceiling — it lands in the
  Q4_K dequant-compute band (§2.10 field guide), i.e. decode is INSTRUCTION-bound, not
  memory-bound. The earlier "~484 GB/s line / MI50-bound / 2:1 weights rebalance" reasoning was
  wrong on two counts: 484 GB/s is the *MI25's* spec, not the MI50's (1024 nominal / 843
  measured), and the rebalance lever is dead.
* Prefill is compute-bound on the f16 path. ISA facts verified 24 Dec with our own toolchain
  (llvm-mc/objdump probes against the shipped toolchain): `__hfma2` DOES lower to packed
  `v_pk_fma_f16` on gfx906 (scream-mi50's FINDINGS right, an early note of mine doubting that
  wrong), while **MFMA does not exist on this ISA** (gfx906 is pre-CDNA; the assembler rejects
  `v_mfma_*`) — so no tensor-core lever for `k_gemm3`. The 308/433 pp ratio vs the P100 pair ≈
  the pair's fp32-rate ratio, i.e. the f16 path already runs at expected ISA speed. Real pp
  levers: geometry balance, occupancy tuning (Code-of-the-Geeks/gfx906-llama-kernels docs/
  isa-notes.md rules: >100 VGPR = latency-hiding death, no full unroll of dequant loops, keep
  multiplies off `v_mul_lo_u32` (quarter-rate), prefer computed masks over LUT gathers), and a
  possible dp4a int8 GEMM (full rate on this ISA, but llama.cpp's Q4_K dp4a path is *slower*
  here — 265 pp — so this is not the obvious win it looks like).
* Decode sanity vs independent data: their measured "bandwidth reality" table puts gfx906 Q4_K
  matmul at 400-480 GB/s effective; we read 7.89 GB x 58.8 = **464 GB/s** on the MI50-16 side —
  at the ceiling of that band. Corroborates the MI50-16-bound diagnosis.

## 5. Drafter status — RESOLVED same day (converter recipe in BENCHMARKS.md)

`mg_draft.cuh` wants: layer matrices **Q4_K**, conv-proj/selector tensors **BF16**, norms F32.
The Meta `dflash-...-INT4-Q4_K.gguf` file is off HF (ggml-org repo has BF16/Q4_0/Q8_0; unsloth
has Q4_K_M 1.88 GB — mixed Q6_K, rejected). Resolution: llama-quantize with a per-tensor type
file converts the 5.6 GB BF16 original to the exact contract in ~25 s (1.74 GB, loads at
1.00 GiB a card). With it: 118 tok/s (short prompt) / **135 tok/s** (1.9k prompt, 100 % draft
acceptance), engine-asserted output identity (`SAME`). Engine numbers above therefore improve
to the drafter figures.

## 5b. Original drafter-gap note (kept for the record)

`mg_draft.cuh` wants: layer matrices **Q4_K**, conv-proj/selector tensors **BF16**, norms F32.
The Meta `dflash-...-INT4-Q4_K.gguf` file is off HF (ggml-org repo has BF16/Q4_0/Q8_0; unsloth
has Q4_K_M 1.88 GB — mixed Q6_K, rejected). No local file loads as-is. Plan: small ggml-based
per-tensor converter from `dflash-...-BF16.gguf` (5.56 GB) quantizing only the matrices the
engine Q4_K-loads. Engine runs fine without the drafter (verified).

## 5c. Post-publication port addition (24 Dec evening): the f16 exchange wire, `MG_X16`

Profiling the tuned engine (rocprofv3) said prefill is ~85 % `k_gemm3` and the rest is the
cross-card exchange, and the wire under it is a mapped-host ring at 13.6/12.3 GB/s r/w
(BANDWIDTH-CHECKS.md; P2P is off the table on this board). So: send fewer bytes. `k_gemm3`
already keeps its products as f16 pairs until the fold, so it gained an optional `P16` output
(one `cvt` pair per row-octet, beside the f32 store), a new `k_join16` sends one 64-bit ring
word per **two** partials (same count-tagged protocol), and `MG_X16=1` routes both reading
hops (Wo, Wdown) through it. ~10 % prefill on top of `MG_XDMA=0`, decode paths untouched.

Lossy by construction (the cross-card sum adds f16-rounded partials) — measured cost in
BENCHMARKS.md: byte-identical 256-token greedy output vs the f32 wire, identical mean NLL and
top-token agreement over 31k real tokens, greedy prose trajectories separate after ~100
tokens. Default **off**; the engine prints `exchange ... in f16 (MG_X16: lossy...)` at start
so no one runs it by accident. Files touched: `mg_pf3.cuh` (P16 out), `mg_kern.cuh`
(`k_join16`/`x_wait16`), `mg_pf.cuh` (pass-through), `mg.cu` (allocation, two call sites).

## 6. Next steps (proposed order)

1. Cool-down-protocol bench + power/clock/temp logging; compare vs our llama.cpp single- and
   two-card baselines on the same harness; `--ctx` sweep incl. 1M fit check (README: 15.7 GB a
   card on P100 -> our 16.37 GB usable, expect tight).
2. ~~Prefill knobs~~ — DONE same evening: tuned `MG_FA=1 MG_CHUNK=2048 MG_WATTN=0 MG_XDMA=0`
   (+31 %) and the port's own `MG_X16=1` f16 wire (+44 % total) — see 5c and BENCHMARKS.md.
   (`iommu=pt` verified on the kernel cmdline; ASPM-off still open, needs reboot.)
3. ~~DFlash-2 drafter converter~~ — DONE same day: 118-135 tok/s with drafter (BENCHMARKS.md).
4. ~~Bandwidth-balanced split~~ — RULED OUT by measurement: cards symmetric (843/892 GB/s read
   stream), plain decode is Q4_K dequant-compute-bound (BANDWIDTH-CHECKS.md).
5. Serving: port `serve/mg_server.py` (needs a tokenizer — build `llama-tokenize`-equivalent
   `m5n_tok` from llama.cpp sources, CPU-only) + run script with device masking +
   guard against another split engine sharing the same two cards.
6. ~~MFMA prefill GEMM~~ — **impossible, corrected 24 Dec**: gfx906 predates MFMA (verified
   against our own assembler). Remaining pp levers: occupancy per the isa-notes rules,
   geometry, maybe a dp4a int8 GEMM (caution: llama.cpp's Q4_K dp4a path is *slower* than our
   f16 path on this model), prefill chunk sweep + `MG_PF3`/`MG_FA` switch matrix first.
7. Optional: 3-card variant? (the third card here is busy; not planned).

Update 24 Dec (post-review): read the `gfx906-llama-kernels` docs — their
scream-mi50-port.md confirms the CUDA->gfx906 shim route generalizes ("P100-era ports almost
free: HIP replaces PTX emulations with native dp4a / v_pk_fma_f16"), warns that **HIP HW-queue
mux deadlocks device spin-waits that share a queue** (our host-ring exchange ran clean — the
cross-card waits ride separate per-device queues; still the #1 suspect if a future switch
config hangs), and that their reported decode "350 t/s ceiling" was a **dead HBM stack on the
lab card, not silicon** (a good reminder to distrust ceiling claims from single cards).

## 7. Constraints honored

* Device masking: `HIP_VISIBLE_DEVICES=1,2` (MI50-16,VII), `HSA_OVERRIDE_GFX_VERSION` unset,
  `ROCR_/GGML_VK_VISIBLE_DEVICES` unset. `ulimit -c 0` on engine runs.
* Public-repo data policy applied to this repo: engine facts, methodology and results only — no
  LAN addresses, service ports, local paths or identifiers.
* Live services on the third card: never addressed.
