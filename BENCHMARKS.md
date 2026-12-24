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

Reproduce: `mg-gfx906 --model UD-Q4_K_XL.gguf --tokens prompt.bin --gen 512 --ctx 4096`
(prompts = raw int32 ids, 20 tok / 1901 tok; tokenizer output piped through the engine).

## Correctness gate (passed)

Greedy 24-token continuation of a 20-token code prompt, engine-mg gfx906 vs llama.cpp v1.2.0
`llama-server -ngl 0` (CPU, temp 0) on the **same GGUF file**: outputs **byte-identical**
(` ```python\ndef merge_sorted_lists(list1, list2):\n merged = []\n i = j = 0 `). The engine's
`tools/compare.py` (KLD + top-1 vs a llama.cpp `ref_dump` reference) is the fuller upstream gate.

## Reference points

| config | prefill | decode | note |
|---|---|---|---|
| **engine-mg gfx906, VII + MI50-16 (this port)** | **308** | **58.3** | even split, no drafter |
| engine-mg CUDA, 2x Tesla P100 @125 W (upstream) | 433-486 | 52 | 85-94 with DFlash-2 drafter |
| llama.cpp v1.2.0, 1x MI50 (gfx906) | 265.3 | 31.5 | Q4_K_XL, llama-bench |
| llama.cpp furnace fork, 1x Radeon VII | 267 | 25-34 | REPACK=0 + DFlash-2 IQ3_M draft chain |

## Analysis

* **Decode is bound by the MI50 16 GB side of the split.** The even geometry streams 7.89 GB of
  weights per card per token; at 58.8 tok/s that is **464 GB/s** — 96 % of the MI50's 484 GB/s
  line, and at the top of the 400-480 GB/s band independently measured for Q4_K matmuls on this
  ISA (gfx906-llama-kernels, docs/isa-notes.md). The VII (~1000 GB/s) idles proportionally.
  A bandwidth-balanced row split (~2:1 toward the VII — the FFN and vocab matrices already
  accept arbitrary row fractions; attention is GQA-group-quantized so heads stay even) projects
  **85-95 tok/s** before any drafter.
* **Prefill is f16-compute-bound and at expected ISA speed**: 308/433 ≈ the two pairs' fp32/FMA
  rate ratio. There is no tensor-core escape on gfx906 (no MFMA); next levers are the upstream
  switch matrix (`MG_PF3`, attention variants), occupancy tuning by the ISA rules
  (VGPR pressure, no full unroll, `v_mul_lo_u32` traps), and possibly a dp4a int8 GEMM — with
  the caveat that llama.cpp's own Q4_K dp4a path is *slower* than this f16 path on this model.
* Upstream headroom not yet in these numbers: **DFlash-2 drafter** (their P100: 52 -> 85-94)
  and larger-context attention config sweeps.
