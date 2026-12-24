# Benchmarks — engine-mg on gfx906 (Radeon VII + MI50 16 GB)

Box: desktop (Threadripper-class, PCIe, no P2P between the two run cards), **Radeon VII**
(16 GB HBM2, ~1000 GB/s, PCI 1002:66af) + **Instinct MI50** (16 GB HBM2, ~484 GB/s, PCI
1002:66a1), both gfx906. A third MI50 32 GB runs production serving and is never addressed.
Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (28B dense, 731 tensors = 418 Q4_K + 313 F32),
loaded **unpatched**. Engine: this repo, `mg-gfx906` sha256 `6b3b8daa…3026f`,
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
