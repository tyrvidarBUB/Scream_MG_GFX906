# Scream engine-mg on gfx906 — Muse Glimmer 1.5 30B on Radeon VII + MI50 16 GB

A port of [`Megla123/Scream-P100`](https://github.com/Megla123/Scream-P100)'s **engine-mg** (the
dense 30B two-card split engine for Muse Glimmer 1.5, written for Tesla P100 / CUDA sm_60) to
**HIP / gfx906**, running on two consumer/pro data cards: one **Radeon VII** (16 GB, 08:00.0) +
one **Instinct MI50** (16 GB, 0d:00.0). No upstream project carried engine-mg on AMD:
[`ken2425pm/mi-scream`](https://github.com/ken2425pm/mi-scream) ports the MoE siblings to gfx900
(gfx906 "planned", engine-mg absent); [`Code-of-the-Geeks/scream-mi50`](https://github.com/Code-of-the-Geeks/scream-mi50)
ports the MoE engines to gfx906 but does not include engine-mg. This repo is that missing piece.

**Result:** decode **79-135 tok/s** with the DFlash-2 drafter (identity-preserving, verified;
band depends on draft acceptance — content type), **58-60 tok/s** plain, prefill **403 tok/s**
bit-exact-tuned (**450** opt-in f16 exchange wire; 308 default) on
`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` loading **unpatched** — byte-identical greedy output vs
llama.cpp CPU on the same file. **1M context fits both cards
(15.1 GiB each incl. drafter) at 121.6 tok/s.** Above the reference NVIDIA P100 pair's numbers
(52 plain / 85-94 drafted) and ~4x llama.cpp decode on
one VII — prefill reaches their ballpark (450 vs their 433 at 125 W capped clocks, bit-exact
403 = 93 %). Details:
[`BENCHMARKS.md`](BENCHMARKS.md); measurement notes and one retracted theory:
[`BANDWIDTH-CHECKS.md`](BANDWIDTH-CHECKS.md).

## What engine-mg is

Dense 28B Muse Glimmer (Q4_K native, 48 layers, GQA 32/8, vocab 202k, 1M context) split across
two GPUs with every matrix row-sharded (16/32 query heads, half FFN hidden, half vocab per
card), hand-written HFMA2/f16 kernels (`k_lr` decode GEMV, `k_gemm3` prefill GEMM, `k_fa2`/
`k_wattn` attention), cross-card partials through an exchange ring, CUDA graphs optional, and a
DFlash-2 speculative drafter. Upstream reference on 2x Tesla P100 @125 W: 52 tok/s plain, 85-94
with the drafter, 433-486 tok/s reading.

## Why the port was small

Audit of all 9.3k lines of engine-mg, cross-checked against the measured gfx906 ISA facts in
[`Code-of-the-Geeks/gfx906-llama-kernels`](https://github.com/Code-of-the-Geeks/gfx906-llama-kernels)
(docs/isa-notes.md — read it before any gfx906 kernel work):

* **Zero inline PTX**, no mma/wmma (gfx906 has no MFMA anyway — that is CDNA and newer), no
  cp.async, no cooperative launch, no ballots in the engine kernels.
* 43 `__shfl_xor_sync` sites, **all with xor offsets <= 16** — on wave64 those never cross a
  32-lane half, and the compat shim pins warp32 semantics regardless. One `__syncwarp` no-op'd.
* All shared memory uses <= ~43.7 KB with **no dynamic-smem opt-in** anywhere — under gfx906's
  64 KB LDS (the thing that killed the Strata gfx906 port attempt).
* `__hfma2`/`half2` f16 math: HIP lowers `__hfma2` to native `v_pk_fma_f16` (verified by
  objdump of our own build) — the f16 paths keep their packed-FMA speed.
* Cross-card exchange: engine-mg already ships a pinned-host-memory mode (`MG_XCHG=host`,
  NaN-sentinel handshake); on this PCIe box P2P self-falls-back to it — the same host-ring
  pattern mi-scream and scream-mi50 proved on 2x16 GB GCN hardware.
* The model file: `*-UD-Q4_K_XL.gguf` is 418 Q4_K + 313 F32 tensors, exactly what engine-mg's
  strict loader demands (matrices Q4_K, norms F32). **No conversion, no loader patch.**

## What the port is

* `src/` — engine-mg sources + `src/gfx906/`: the compat shim from
  [`scream-mi50`](https://github.com/Code-of-the-Geeks/scream-mi50)
  (`gfx906_compat.h`: cuda*->hip* mappings, warp32-on-wave64 helpers, `__ldg` -> plain loads,
  P2P graceful degradation, `cuda_runtime.h`/`cuda_fp16.h` forwarder headers) plus this port's
  two-line `mg_extra.h` (`using half = __half; using half2 = __half2;`).
* **One source edit** vs upstream engine-mg: `mg_pf.cuh` `gemm_half()` (the cuBLAS HGEMM
  experiment, `MG_PF_HALF=2/3`) is compiled out under `FNX_GFX906` — upstream's own README
  measures it slower than the hand kernels, so it is dead weight on this ISA.
* **One port addition**: `MG_X16`, the f16 exchange wire (`mg_pf3.cuh` P16 output,
  `mg_kern.cuh` `k_join16`, two call sites in `mg.cu`) — opt-in, default off, rationale and
  measured quality cost in PORT-REVIEW §5c / BENCHMARKS.md. Everything else runs as upstream wrote it.
* `build-mg-gfx906.sh` — one-TU build: `hipcc -x hip --offload-arch=gfx906 -O3
  -fno-fast-math -ffp-contract=fast -include gfx906_compat.h -include mg_extra.h`, links only
  `amdhip64` (no BLAS). No `sassfix.py` (NVIDIA register-bank patcher) and no power-ramping
  module (nvidia-smi based).

Built with a community patched ROCm 10.0 tree targeting gfx906; `ROCM=/opt/rocm` should work on
any ROCm >= 6.x (`--offload-arch=gfx906`).

## Build

```sh
ROCM=/opt/rocm ./build-mg-gfx906.sh        # -> build-gfx906/mg-gfx906
```

Micro-benchmarks and probes (all build commands in each file's header comment):
`tools/gemm3bench.cu` sweeps the `k_gemm3` template knobs on the engine's real matrix shapes
(source of the per-shape findings in BENCHMARKS.md), `tools/gemmbench.cu` times `k_gemm` with
variants (its cuBLAS rows are `#ifdef FNX_GFX906`'d out — no BLAS link), `tools/joinbench.cu`
and `tools/lrbench.cu` the exchange and decode kernels; `probes/` has the wire/PCIe probes
(`ringbw.hip`, `p2p_probe.hip`, `bw*.hip`) behind BANDWIDTH-CHECKS.md.

## Run

Point the two logical cards at your two 16 GB gfx906 GPUs (order = device 0,1) and give it raw
token ids:

```sh
export HIP_VISIBLE_DEVICES=<idxA>,<idxB>    # two gfx906 cards; unset HSA_OVERRIDE_GFX_VERSION
export MG_FA=1 MG_CHUNK=2048 MG_WATTN=0 MG_XDMA=0   # tuned for gfx906: +31 % prefill, +5 % decode
export MG_X16=1                            # optional: f16 exchange wire, +44 % prefill total (lossy, opt-in)
./build-gfx906/mg-gfx906 --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    [--drafter dflash-MGmix.gguf] \
    --tokens prompt.bin --gen 512 --ctx 4096
```

`--drafter` takes the DFlash-2 file (any of your own; ours comes from the Q4_K+BF16 conversion
recipe in [`BENCHMARKS.md`](BENCHMARKS.md), 1.74 GB = 1.00 GiB a card) — with it the engine
runs each prompt twice, drafted and undrafted, and asserts the outputs match. `--ctx 1048576`
fits on 2x16 GB cards (14.1 GiB each, 15.1 with drafter) with no allocation-time decode penalty
(writing deep in a long prompt does cost — quantified in BENCHMARKS.md); `run-example.sh` is
this whole recipe as a script.

`prompt.bin` = little-endian int32 token ids (BOS token 200000 first). Tokenize with any GGUF
tool (e.g. `llama-tokenize -m <same gguf> -f prompt.txt`). Greedy decoding; `tools/detok.py`
decodes ids back to text with the model's own vocabulary. Memory knobs: `MG_PARK_MIB=0` skips
the ~8 GiB pinned pool (host-RAM-frugal boxes), `MG_EMB_RAM=1` keeps the embedding table
streaming-friendly (small decode win). `serve/` + `tools/compare.py` (KLD parity vs a
llama.cpp reference dump) carry over from upstream and work with the HIP build.

## Status

* [x] builds clean for gfx906; loads UD-Q4_K_XL unpatched (7.34 GiB a card, ~27 s)
* [x] correctness gate: greedy tokens byte-identical vs llama.cpp CPU (temp 0, same file)
* [x] decode 58.3 tok/s plain (tg512 x3), **118-135 tok/s with DFlash-2** (x3, `SAME` identity
      checks), prefill 308 tok/s (pp1901 x2), ctx 4096
* [x] DFlash-2 drafter working — converter recipe from the BF16 original in
      [`BENCHMARKS.md`](BENCHMARKS.md) (no published GGUF fits the loader's Q4_K+BF16 contract)
* [x] bandwidth checks done (see BANDWIDTH-CHECKS.md): cards symmetric, exchange ring not a
      bottleneck, plain decode is Q4_K dequant-compute-bound — geometry rebalance ruled out
* [ ] server bring-up (`serve/mg_server.py`) on these cards
* [ ] vision path (upstream: "later", mmproj loader rejects F16 tensors)

## Provenance and license

Engine code: (c) Megla123 / Scream-P100 contributors, MIT — `LICENSE` and `NOTICE.md` preserved.
Compat shim: (c) Code-of-the-Geeks/scream-mi50 contributors, MIT (fork of Scream-P100).
gfx906 instruction facts: [Code-of-the-Geeks/gfx906-llama-kernels](https://github.com/Code-of-the-Geeks/gfx906-llama-kernels)
(MIT). This repo's additions (`mg_extra.h`, `build-mg-gfx906.sh`, the `#ifdef`, docs): MIT, 2026.

ISA notes we verified ourselves and that shaped this port: **gfx906 has no MFMA** (matrix cores
arrive at gfx908/CDNA), `v_pk_fma_f16` exists and `__hfma2` lowers to it, `v_dot4_i32_i8` (dp4a)
is full-rate, `v_mul_lo_u32` is quarter-rate, vector LUT gathers lose to ALU recompute, and
Q4_K-class matmuls top out around 400-480 GB/s effective on these cards — our plain decode
reads 7.89 GB a card per token at 58.8 tok/s = 464 GB/s: inside that band while raw read
streams hit ~850+, i.e. the dequant kernels, not the memory system, set the pace.
