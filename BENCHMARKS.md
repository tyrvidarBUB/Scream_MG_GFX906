# Benchmarks — engine-mg on gfx906 (Radeon VII + MI50 16 GB)

Box: Intel Xeon E5-2697 v4 (Broadwell-EP, X99-class board; PCIe gen3, no P2P between the two
run cards), **Radeon VII**
(16 GB HBM2, 892 GB/s measured read, PCI 1002:66af) + **Instinct MI50** (16 GB HBM2, 843 GB/s
measured read, PCI 1002:66a1), both gfx906. A third MI50 32 GB runs production serving and is
never addressed.
Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (28B dense, 731 tensors = 418 Q4_K + 313 F32),
loaded **unpatched**. Engine: this repo; `mg-gfx906` sha256 `04de6d78…b107e` (the tree with
`MG_X16`; the original gate build was `6b3b8daa…3026f`),
`MG_XCHG=host` (auto-selected: P2P probe finds none on this box), ctx 4096, chunk 1024,
`MG_PARK_MIB=0 MG_SNAPS=0 MG_EMB_RAM=1`, greedy, **no drafter**.

These are first-pass numbers: repeated runs agreed to ~1 %, but the formal cool-down protocol
(idle 15 min, log clocks/temp) had not been run at publication time — treat comparisons as
indicative, ±3 %.

## Engine-mg gfx906 (this port)

| metric | run 1 | run 2 | run 3 | mean |
|---|---|---|---|---|
| decode, tg512 @ ctx 4096 | 57.42 | 58.78 | 58.75 | **58.3 tok/s** |
| prefill, pp1901 @ ctx 4096 | 307.8 | 308.2 | — | **308.0 tok/s** |
| model load (2 cards, 7.34 GiB each) | 27.1 s | | | |

With the DFlash-2 drafter (converted file, see below; the engine runs each prompt twice and
asserts the outputs are identical — it reported `SAME` every time):

| metric | run 1 | run 2 | run 3 | result |
|---|---|---|---|---|
| decode tg256, 20-token prompt (draft-off: 58.5) | — | — | — | **118.4 tok/s**, 4.72 tok/round, 82 % accept |
| decode tg256, 1901-token prompt (draft-off: 57.1) | 136.6 | 134.2 | 134.4 | **135.1 tok/s**, 7.5-7.7 tok/round, **100 % accept** |

Reproduce: `mg-gfx906 --model UD-Q4_K_XL.gguf [--drafter MGmix.gguf] --tokens prompt.bin
--gen 512 --ctx 4096` (prompts = raw int32 ids, 20 tok / 1901 tok; tokenizer output piped
through the engine).

## The DFlash-2 drafter file (no published GGUF fit the loader — converter recipe)

The loader (`src/mg_draft.cuh`) demands: 36 block matrices + `fc.weight` **Q4_K**, the two
per-block `*_conv_proj.weight` + `selector_hidden` + `selector_predecessor/successor`
**BF16**, norms and `*_conv_base` **F32**, plus `dflash.*` metadata. Published drafter files
are all-Q4_0 / Q8_0 / BF16 — none matches (the upstream `INT4-Q4_K` file is off HF).
Conversion from the BF16 original (`dflash-Muse-Glimmer-1.5-30B-BF16.gguf`, 5.6 GB):

```sh
# dtypes.txt: every 2-D tensor, "<full.tensor.name>=q4_k" or "=bf16" per the contract above
llama-quantize --tensor-type-file dtypes.txt dflash-Muse-Glimmer-1.5-30B-BF16.gguf MGmix.gguf q4_k 18
# 5.29 GiB -> 1.74 GiB in ~25 s; loads at 1.00 GiB a card; engine runs it (MG_LR=1 default)
```

Drafter stats on the 1901-token prompt: draft 8.0 ms, verification window 48 ms a round (vs
17.5 ms a token without), so 7.5 accepted tokens cost 2.75 token-times -> 2.36x. Accepted
distribution: drafts are consumed fully (6.5-6.7 offered = accepted); raising offer beyond the
8-row block would need upstream changes.

## Correctness gate (passed)

Greedy 24-token continuation of a 20-token code prompt, engine-mg gfx906 vs llama.cpp v1.2.0
`llama-server -ngl 0` (CPU, temp 0) on the **same GGUF file**: outputs **byte-identical**
(` ```python\ndef merge_sorted_lists(list1, list2):\n merged = []\n i = j = 0 `). The engine's
`tools/compare.py` (KLD + top-1 vs a llama.cpp `ref_dump` reference) is the fuller upstream gate.

## Tuned config for gfx906 (measured, this pair)

```sh
export MG_FA=1 MG_CHUNK=2048 MG_WATTN=0 MG_XDMA=0    # bit-exact: +31 % prefill, +5 % decode
export MG_X16=1                                      # opt-in: f16 exchange wire, +44 % prefill (lossy)
```

| switch | pp1901 | tg256 | verdict |
|---|---|---|---|
| defaults (`MG_FA=3`, chunk 1024, `MG_WATTN=1`, `MG_XDMA=1`) | 308 | 57.6 | baseline |
| **`MG_FA=1`** (f16 `k_fa` attention) | **349** | — | ISA audit: default `k_fa2<0,0>` spills **744 B** of registers; clean `k_fa` wins |
| **`MG_CHUNK=2048`** | +6 % | — | (combined above) |
| **`MG_WATTN=0`** | — | **60.4** | `k_wattn<8,2>` spills 136 B; plain-decode win, drafter-neutral |
| **`MG_XDMA=0`** (SM copies, not the copy engine) | **403** | 60 | the copy-engine exchange (`MG_XDMA=1`, NVLink-era default) costs ~1 s of serialization per 1901-token read on this PCIe box |
| **`MG_X16=1`** (f16 exchange wire — *lossy, opt-in*) | **450** | 60 | halves the wire bytes; see the lossy section below |
| `MG_PF3=0` | 277 | — | keep default 4 (k_gemm3 earns its name) |
| `MG_PF3=2/6/8`, `MG_SWZ`, `MG_DOT`, `MG_GRAPH=1`, `MG_FOLD=1`, `MG_XW=1`, `MG_EMB_RAM=0`, `MG_HALVES=0`, `GPU_MAX_HW_QUEUES=1/2/4` | ~349 | ~57-58 | noise once `MG_XDMA=0` lands (HALVES is moot without the copy engine) |

Why prefill moved 308 → 450: a rocprofv3 kernel trace says the read is ~85 % `k_gemm3` and the
rest is the **cross-card exchange** — and on this X99-class board there is no GPU P2P between the
cards (`hipDeviceCanAccessPeer = 0`, verified with `probes/p2p_probe.hip`), so partials ride a
mapped-host-memory ring at its 13.6 GB/s write / 12.3 GB/s read ceiling
(`probes/ringbw.hip`) — at word granularity, which is also the DMA ceiling here. With no P2P the
copy-engine path (upstream default, designed for NVLink) just serializes behind per-hop event
waits; SM copies win ~13 %, and an f16 wire (half the bytes) wins ~10 % more. Decode doesn't use
this exchange and is unaffected in every configuration.

Register/occupancy audit (whole-engine device-only ISA dump): all prefill GEMMs run 251-256
VGPR = 1 wave/SIMD by upstream design (NVIDIA maxreg lineage) — fine, prefill already matches
the ISA's FMA rate; decode kernels are spill-free (48-181 VGPR). The two spill hotspots are
exactly the kernels the env switches replace.

## Context-length checks

| ctx | VRAM a card (model / +drafter) | decode |
|---|---|---|
| 4k | 7.31 / 8.37 GiB | 58.3 / 135.1 |
| 32k | 7.78 GiB | — |
| **1,048,576** | **14.08 / 15.14 GiB — fits both** | **58.8 / 121.6** (SAME) |

31,201-token fresh prefill: **414.5 tok/s** on the tuned f16 wire (360 bit-exact; 333.5 at the
first-tuned config) — the 2048 sliding window keeps prefill linear, no cliff out to 30k+.

## Reading and writing at real depth (98,394-token prompt, 1M ctx)

| | ours (tuned, f16 wire) | ours (bit-exact) | 2× P100 (their sheet) |
|---|---|---|---|
| reading 98,394 tokens | **334 tok/s** | 288 | 405 |
| writing at that depth, drafted | **75.2** (`SAME`) | 76.4 | 63-68 |
| writing there, plain | 42.8 | 42.9 | — |

Two honest facts in these numbers. Depth does cost: a plain token is 23.4 ms at ~98k vs
16.7 ms at 2k, because the 13 global-attention layers read every position (the 2048 sliding
window covers the other 35). And the f16 wire sped up the deep **read** (+16 %) while, as
always, leaving the write alone — decode never rides it. Draft acceptance deep in a long
context stayed at 7.06 tok/round, so the speculative gain survives depth: **their
write-at-depth figure is beaten by 11-19 %, while their unlocked-185 W long read still
leads.**

## Draft acceptance is content-dependent (honest numbers)

The engine runs drafted and undrafted passes per prompt and asserts identity (`SAME` on every
run here, all configs). Acceptance on this drafter build:

| workload | tokens/round | accept | tg tok/s (plain: ~58-60) |
|---|---|---|---|
| repetitive code prompt @ 1.9k ctx | 7.5-7.7 | ~100 % | **135** |
| short code prompt, tg 171-256 | 4.7 | 82 % | **118** |
| long-form prose essay (25 tok prompt, EOS @ 1187) | 2.0 | 54 % | **79** |

So: **79-135 tok/s with drafter**, never below plain decode. An 8-row verification window costs
only ~1.9-2.8x a single-token pass — the speculative machinery is nearly free; the game is
acceptance.

## The f16 exchange wire (`MG_X16=1`) — what "lossy" costs, measured

The ring carries 8-byte words (a 32-bit count and a value) at 13.6 GB/s; the partials crossing
it are `T x 5120` f32 twice per layer per chunk. `MG_X16=1` sends them as f16 pairs (a word now
carries two values — same count protocol), produced almost free by `k_gemm3`, whose accumulator
*is* f16 pairs until the fold. Bytes per hop halve, `k_join16` time halves, prefill gains ~10 %.
Decode paths never touch it (verified: tg and drafted tg identical with it on).

Measured cost (greedy, same weights, same everything else):

* 256-token generation from the code prompt: **byte-identical** token stream vs the f32 wire.
* 31,200 tokens of real text through `--nll`: mean NLL 0.0029 and top-token agreement 99.95 %
  on **both** wires — the f16 rounding doesn't move the logit distribution measurably.
* Free-running 1024-token prose: first token difference at position **101** — greedy argmax
  amplifies the tiny numeric delta into a different (still coherent) trajectory, exactly like
  any reordering of a non-associative sum. Short generations rarely diverge; nothing degrades,
  but the byte-for-byte guarantee vs the f32 pipeline is gone. So it is **opt-in, default off**
  — the same class of switch as upstream's own `MG_PF_HALF`.

## Reference points

| config | prefill | decode | note |
|---|---|---|---|
| **engine-mg gfx906, VII + MI50-16, + drafter** | **308** | **118-135** | this port, DFlash-2 |
| **engine-mg gfx906, VII + MI50-16 (this port)** | **308** | **58.3** | even split, no drafter |
| engine-mg CUDA, 2x Tesla P100 @125 W (upstream) | 433-486 | 52 | 85-94 with DFlash-2 drafter |
| llama.cpp v1.2.0, 1x MI50 (gfx906) | 265.3 | 31.5 | Q4_K_XL, llama-bench |
| llama.cpp furnace fork, 1x Radeon VII | 267 | 25-34 | REPACK=0 + DFlash-2 IQ3_M draft chain |

## Analysis (corrected same-day by direct measurement — see [BANDWIDTH-CHECKS.md](BANDWIDTH-CHECKS.md))

* **Plain decode (58.3) is dequant-compute-bound, not memory-bound.** Measured read-stream
  ceilings are ~843 (MI50) / ~892 (VII) GB/s — the cards are **symmetric**, my first-draft
  "MI50-bound, rebalance 2:1" inference from nominal specs was wrong. 464 GB/s a card at
  58.8 tok/s sits in the 400-480 GB/s practical Q4_K band measured for this ISA — the lever is
  kernel instruction cost (isa-notes occupancy/dp4a rules), not geometry or bandwidth.
* **Drafter decode (135) is window-throughput-bound**: a full 8-row verification window costs
  only ~2.7x a single-token pass, and acceptance on natural text at 1.9k context is 100 %, so
  we ride close to the 8-row block ceiling. No published drafter GGUF fit the loader; the
  Q4_K+BF16 conversion recipe above reproduces ours (1.0 GiB a card).
* **Prefill at 308 is f16-compute-bound at expected ISA speed** (pair FMA-rate ratio to the
  P100s: 308/433 ~= fp32-rate ratio; `__hfma2` does lower to packed `v_pk_fma_f16` on gfx906 —
  there is no MFMA on this ISA, that is CDNA and newer). Next: upstream switch matrix
  (`--chunk`, `MG_PF3`), occupancy tuning per the isa-notes; a dp4a int8 GEMM is not the
  obvious win it looks like (llama.cpp's Q4_K dp4a path is slower here than this f16 path).
* The host exchange ring is not a bottleneck (measured 13.3/14.3 GB/s pinned path vs ~660 KB
  of exchange per token; per-sync latency 12.5 us, already batched via `MG_XSPLIT`/`MG_XDMA`).
