# Bandwidth checks — measured on this pair, and what they did to my assumptions (2026-12-24)

I published first numbers claiming decode was "MI50-16-bound at 96 % of its 484 GB/s line" and
projected a bandwidth-balanced 2:1 split as the next +40 % lever. That was **inference from
nominal specs. I then measured, and it was wrong.** Recording it because the correction is the
useful part.

Probes (`bw_small.hip`, `bwread.hip`, `bwcheck.hip` — hipcc, TheRock gfx906 toolchain, run on
the engine's two cards while idle):

| probe | MI50 16 GB | Radeon VII | note |
|---|---|---|---|
| DtoD copy 64 MiB | 757 GB/s r+w | 773 GB/s r+w | copy-engine bound, doesn't discriminate |
| **read stream 2 GiB (`__ldg` float4)** | **843 GB/s** | **892 GB/s** | the metric decode streams against |
| pinned HtoD / DtoH (1 GiB) | 13.3 / 14.3 GB/s | 13.3 / 14.3 GB/s | the `MG_XCHG=host` ring path |
| 12 KB copy + sync round trip | 12.6 us | 12.5 us | ring is latency-bound, not BW-bound |

Conclusions:

1. **The cards are effectively symmetric** for read streaming (both nominal 1024 GB/s -> measured
   843 vs 892; the VII's oft-quoted "2000" is its *effective memory clock* in Mbps, not bandwidth).
   The "rebalance weights 2:1 toward the VII" plan is dead; the even split is
   geometrically right for this pair.
2. **Decode is not memory-bound.** 7.89 GB a card per token at 58.8 tok/s = 464 GB/s = only
   ~55 % of the read ceiling. It lands exactly in the 400-480 GB/s band that
   [gfx906-llama-kernels](https://github.com/Code-of-the-Geeks/gfx906-llama-kernels) measured
   as the practical Q4_K **dequant-compute** ceiling on this ISA — instruction cost, not the
   memory system. Kernel-side levers per their isa-notes (VGPR/occupancy, computed masks over
   gathers, dp4a int8 dots) are the only paths to a higher plain-decode number.
3. **The host ring is not the bottleneck** either: ~660 KB/token of exchange needs 50x less
   bandwidth than the pinned path delivers. The 12.5 us per-sync latency matters per round, but
   the engine already batches (xsplit 4, xDMA on by default).
4. `GPU_MAX_HW_QUEUES` sweep {default,1,2,4}: 59.4 / 59.3 / 59.0 / 58.9 tg256 — noise. No free
   launch-side wins (and no HW-queue deadlock from the host-ring spin-waits at any setting).
5. Spec-sheet bandwidth numbers were the trap; **measure read-stream first, theorize second.**

## The ring wire, measured where the engine actually rides it (later that evening)

The optimization pass needed the exact ceiling of the exchange's memory, so two more probes:

* `probes/p2p_probe.hip` — between these two cards `hipDeviceCanAccessPeer = 0`: no PCIe P2P on
  this X99-class board (E5-2697 v4), so the exchange is the mapped-host-memory ring, always.
* `probes/ringbw.hip` — that ring from a GPU kernel: **13.6 GB/s writes / 12.3 GB/s reads** at
  the engine's 8-byte word granularity (count + value), 13.2/14.3 GB/s through the copy engines.
  Batching to 16–32 bytes per thread *hurts* (2-3 GB/s — the write-combining window up front is
  small; the engine's word-per-element protocol is already at the wire's ceiling).

Consequences, all confirmed at 400+ tok/s in BENCHMARKS.md: reading the peer's partials *in
place* (`MG_XDMA=0`) beats the copy-engine pipeline only because the alternative pays the same
wire *plus* per-hop event serialization; and the lever that beats the wire at all is fewer
bytes — two f16 partials per word (`MG_X16=1`, +10 % prefill, measured cost documented there).
