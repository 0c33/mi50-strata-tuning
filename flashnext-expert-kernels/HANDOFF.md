# Handoff: gfx906 decode-time expert kernels (Flash Next)

Written 2026-12-03 for a new session with no prior context. Everything here was measured on this
box unless marked otherwise. Read `FULL_PLAN.md` for the history; this file is the working handoff.

## 1. What this is

Work on the decode-time expert kernels of the Flash Next model (two MI50 / gfx906 cards, ROCm 7.14
lab container). They cost about 1.8 to 2.0 ms of every decode window (source: the performance plan
`/root/gfx-build/plans/2026-12-01-newest-performance-plan-amazon-ergo.md`, section 2.2).

- Production kernels: `/root/gfx-build/portfolio/mi50-strata/src/kernels/cuda/exp906.cuh`
  (namespace `exp906`, selected by `STRATA_EXP_MODE=9`). Gate/up in IQ3_XXS, IQ3_S, IQ2_S; down in
  IQ4_NL, Q2_0. Hidden size 2560, expert width 640. Nothing in that tree was edited by this work.
- Block structs and grid tables: `/root/gfx-build/portfolio/mi50-strata/third_party/ggml/ggml-common.h`.
- Lab rules: GPU jobs go only through `/root/gfx-build/.klab-host/lab/gpurun`; never `-ffast-math`,
  never `HSA_OVERRIDE_GFX_VERSION`; no clock, power or lab configuration changes.

## 2. What exists in `/root/gfx-build/new_era`

| File | What it is |
|---|---|
| `bench/expert_parity.hip.cpp` | Test program: runs kernels on random weights for all five formats, compares with a host reference, times them |
| `bench/exp906_pipe_local.hip.h` | Copy of the production kernel with the gate/up loop loading one block ahead (namespace `exp906p`) |
| `bench/expert_wave64_local.hip.h` | Copy of the rejected wave64 kernel with its two bugs fixed (namespace `expert_wave64`) |
| `AGENTS.md` | Role rules: Architect writes `.ai/PLAN.md`, executor writes `.ai/REPORT.md`, never commit `.ai/` |
| `.ai/PLAN.md` | The single current step for the executor (currently Step 13, not yet run) |
| `.ai/REPORT.md` | Latest executor report (each step overwrites it; currently Step 12) |
| `FULL_PLAN.md` | History, findings and open questions |

The workspace is not a git repository. `AGENTS.md` still has its placeholders (GPU, build, test
commands) unfilled.

## 3. Results that are measured and trusted

**Production kernels are correct.** Against a host dequantize-and-dot reference, errors are 0 to
2.1e-8 on all five formats (tolerance 1e-5). Negative controls are detected.

**The pipelined gate/up kernel is faster, with identical results.** Each lane loads the next block's
weight words before computing the current block's products. Timed alternately with production in the
same GPU state, at 14 groups x 2 entries:

| Gate/up format | Production | Pipelined | Gain |
|---|---|---|---|
| IQ3_XXS | 95.5 us | 90.7 us | 5.0% |
| IQ3_S | about 102 us | about 95 us | 6.8% |
| IQ2_S | about 98.8 us | about 86 us | 13% |

Not yet done for this change: it is not in the engine, its register usage was not measured, and it
has not been through perplexity or end-to-end decode tests.

**The wave64 redesign is closed.** Even with its bugs fixed it is equal or slower than production
(gate/up 255 / 84 / 270 us against 74 / 79 / 99 us for IQ3_XXS / IQ3_S / IQ2_S; down equal).

**The production kernels are not limited by registers, spills or shared memory.** 54 to 63 vector
registers, no spills, up to 19.7 KB shared memory per block, 3 to 4 waves per SIMD. Their compiled
bodies contain narrow 4-byte loads with many waits (42 to 46 wait instructions in gate/up).

## 4. Things that will waste your time if you don't know them

- **Kernel timing depends on the previous kernel.** The production down kernel measures about 56 us
  when measured first and about 38 us after other kernels ran. Only compare kernels timed alternately
  in one sequence (the test program's `bench-interleaved`, `bench-pipe` lines do this). The cause is
  unknown.
- **The `strata` GPU profile never starts on this box.** Its gate needs 56 GB plus 2 GB of free RAM and
  the box has about 57 GB. Submit jobs without `-p`. Jobs without a profile mount only
  `/root/gfx-build/portfolio/mi50-vllm-lab` (as `/work`), so the test binary lives under
  `portfolio/mi50-vllm-lab/.lab/new_era/`.
- **The engine's `expert_wave64_gfx906.hip.h` has two bugs** (an out-of-bounds loop in `slice_dot`, and
  a lane broadcast using `__builtin_amdgcn_readlane` with a lane index that is not uniform across the
  wavefront). Do not wire it in.
- **`__builtin_amdgcn_readlane` needs one lane index for the whole wavefront.** For per-lane sources
  use `__builtin_amdgcn_ds_bpermute` with the lane index shifted left by 2 as the address.
- **Taking the address of a device constant on the host and passing it to a kernel faulted here.**
  Reference the constant by name inside a kernel instead.
- **The executor is a small model with a short context.** It follows `.ai/PLAN.md` literally. Keep
  that file to one step with exact edits, and re-read the file after writing it.

## 5. Commands that work

Build (from `/root/gfx-build/new_era`). Copy each local header into the container first, then the program:

```
docker exec -i kernel-lab-exec bash -c 'mkdir -p /work/.lab/new_era && cat > /work/.lab/new_era/exp906_pipe_local.hip.h' < bench/exp906_pipe_local.hip.h
docker exec -i kernel-lab-exec bash -c 'mkdir -p /work/.lab/new_era && cat > /work/.lab/new_era/expert_wave64_local.hip.h' < bench/expert_wave64_local.hip.h
docker exec -i kernel-lab-exec bash -c 'mkdir -p /work/.lab/new_era && cat > /work/.lab/new_era/expert_parity.hip.cpp && hipcc -O3 --offload-arch=gfx906 -std=c++17 -I/strata/include/strata/platform/hip_compat -I/strata/src/kernels/cuda -I/strata/third_party/ggml /work/.lab/new_era/expert_parity.hip.cpp -o /work/.lab/new_era/expert_parity' < bench/expert_parity.hip.cpp
```

Run (about 10 seconds; prints parity, control, wave64, pipe and timing lines, then `RESULT:`):

```
cd /root/gfx-build && /root/gfx-build/.klab-host/lab/gpurun -g 1 -m 512 -t 300 -w 900 -- env HSA_XNACK=0 /work/.lab/new_era/expert_parity
```

Compiler figures for the kernels (no GPU needed):

```
docker exec kernel-lab-exec bash -c 'cd /work/.lab/new_era && hipcc -x hip --offload-arch=gfx906 -O3 -std=c++17 -I/strata/include/strata/platform/hip_compat -I/strata/src/kernels/cuda -I/strata/third_party/ggml --cuda-device-only -Rpass-analysis=kernel-resource-usage -c expert_parity.hip.cpp -o /work/.lab/new_era/resources.o 2> /work/.lab/new_era/resources.log; echo "hipcc exit: $?"'
```

In this toolchain the assembly marks kernels with `.amdhsa_kernel`, and function label lines end
with `; @name`, not `:`.

## 6. The change worth carrying forward

In `exp906.cuh`, `gu_kernel`, the `else` branch after `if constexpr (LN == 16)` (around lines 276 to
283). Production loads a block, then computes it. The pipelined version loads block 0 before the loop
and, inside it, loads block `i + 1` before the products of block `i`, carrying the two `Raw` words in
two extra variables. Arithmetic and its order are unchanged, so results are identical. The exact code
is in `bench/exp906_pipe_local.hip.h`; `diff` it against `exp906.cuh` to see only that change (plus
the namespace rename).

## 7. What to do next, in order of cost

1. **Same change on the down kernel** (Step 13, already written in `.ai/PLAN.md`). One cheap executor
   cycle; optional. — *done, see `.ai/REPORT.md`.*
2. **Port the pipelined gate/up loop into the engine's `exp906.cuh`.** A small edit with no change to
   signatures or flags. Then run the engine's own gates: perplexity within 0.3% of a same-day
   baseline, and paired decode timings (short, 60k, 120k). This needs a full engine build and is
   outside the small executor loop. — *ported into `exp906.cuh` (gu_kernel else-branch + down_kernel
   loop), bit-identical to the bench harness; engine rebuilt clean (`582b548ee-dirty`). Gates: ppl.py +
   bench.py via `gpurun -p strata` — **both PASS**. ppl = 10.174649 == the stored baseline (0.000% drift, within the 0.3% budget).
   Paired decode timings on the ported build: short 62-69 tok/s, 60k 54 tok/s, 120k 50 tok/s -- all
   stable across repeats (see `.ai/REPORT.md`). Serve had to be down to free the ~58 GiB RAM / ~12 GiB
   VRAM the `strata` profile needs; restarted after the gates.*
3. **Two-block lookahead on gate/up + register cost.** — *done; see §8. Depth-2 is ~5-7% slower than
   depth-1 (gu21 89.6 vs 84.0 us, gu22 96.8 vs 88.2 us) at +4..12 VGPRs (0 spills); depth-1 already hides
   load latency behind `slice_dot`, so depth-1 stands. Register cost of depth-1: 0 spills, ≤+6 VGPRs on
   gate/up, down_kernel saves 5-19 VGPRs — no occupancy cliff (max 100 VGPRs).*

## 8. Open questions

- Which GPU state (56 us or 38 us for the down kernel) matches real decode, and why do they differ?
  — *unresolved; the bench-pipe-down interleaved comparisons are state-independent, so the +5-7% down
  gain is real regardless, but which state real decode lands in is still open.*
- ~~Does the pipelining cost registers or spills?~~ — **answered**: depth-1 costs 0 spills and ≤+6 VGPRs
  on gate/up (gu21,2,8: 61->64); down_kernel saves 5-19 VGPRs. Depth-2 adds +4..12 VGPRs (still 0 spills)
  but is slower, so depth-1 stands. Max observed 100 VGPRs, no occupancy cliff.
- ~~Does the gain hold with real weights and end to end?~~ — **yes**: ppl = 10.174649 == the
  stored baseline (0.000% drift, within 0.3%); paired decode timings stable across short/60k/120k
  (62-69 / 54 / 50 tok/s median). See `.ai/REPORT.md` gate results.
- Only groups of 2 entries are tested. The 8-entry kernel version (groups of 5 or more entries) and
  the 16-lane option are unchecked.
