# Full plan: faster decode-time expert kernels on gfx906 (Flash Next)

Status at Step 13 (planned, not yet run). Current state of the work, decisions and open questions.
Per-step commands and code are not repeated here; each step's evidence is in `.ai/REPORT.md`
(overwritten by every step, so only the latest report still exists).

## Goal

Reduce the time the decode-time expert kernels spend per verify window. The performance plan of
2026-12-01 (`plans/2026-12-01-newest-performance-plan-amazon-ergo.md`, section 2.2) puts "VRAM
expert hits" at 1.8 to 2.0 ms of every decode window and requires each expert format to be verified
against a dequantized reference before any new kernel is integrated.

The kernels concerned live in `portfolio/mi50-strata/src/kernels/cuda/exp906.cuh` and are selected by
`STRATA_EXP_MODE=9`. They handle gate/up in IQ3_XXS, IQ3_S and IQ2_S, and down in IQ4_NL and Q2_0,
at hidden size 2560 and expert width 640.

## How the work is organised

- `.ai/PLAN.md` holds ONE step and is the only file the executor reads. It is overwritten for each step.
- `bench/expert_parity.hip.cpp` is the test program: it runs the production kernels and any kernel copy
  on random weights for all five formats, compares them with a reference computed on the host, and times them.
- Three local copies of kernel headers sit in `bench/`; nothing under the engine tree was edited.
- GPU jobs run through the lab broker without a profile (12 GB limit); the `strata` profile's 56 GB
  gate never clears on this box.
- `new_era` is not a git repository, so nothing has been committed.

## What is established

### A correctness check exists and is trusted

The production kernels match the host reference on all five formats, with errors of 0 to 2.1e-8 against
a tolerance of 1e-5. Three negative controls (activations deliberately shifted) are detected. Two
reference bugs in the test program itself were found and fixed along the way (IQ3 index bytes, a buffer
size); no production kernel has been shown wrong.

### Timing on this GPU must be interleaved

A kernel's time depends on what ran just before it: the production down kernel measures about 56 us
when measured first and about 38 us once other kernels ran. Comparing a "cold" kernel with a "warm" one
is therefore misleading. Every comparison since Step 9 times both kernels alternately in one sequence.
The cause of the two states is not known (clock, memory clock or cache).

### The rejected wave64 kernel had two bugs

`expert_wave64_gfx906.hip.h` in the engine tree was wired in without ever being run against a reference
and failed the perplexity gate (350 against 10.17). Step 6 and Step 7 found the causes:

- an out-of-bounds loop in its dot routine, which left the second half of every 32-value slice undecoded;
- a lane broadcast that passes one lane index for the whole wavefront where different lanes need
  different sources. Replacing it with `__builtin_amdgcn_ds_bpermute` fixed it.

Both bugs are still present in the engine's copy of that header. With both fixed in a local copy the
kernels are correct, but slower than production (Step 9):

| Kernel | Format | Production | Fixed wave64 copy |
|---|---|---|---|
| Gate/up | IQ3_XXS | 74 us | 255 us |
| Gate/up | IQ3_S | 79 us | 84 us |
| Gate/up | IQ2_S | 99 us | 270 us |
| Down | IQ4_NL | 44 to 55 us | 45 to 56 us |

Decision: the wave64 approach is closed.

### The production kernels are not limited by registers or shared memory

Compiler figures at the decode shape: 61 to 63 vector registers for gate/up and 54 to 62 for down,
no spills, 2.9 to 19.7 KB of shared memory per block, 3 to 4 waves per SIMD. The instruction counts
show narrow 4-byte loads with many waits: gate/up has 42 to 46 wait instructions against 8 to 10 load
instructions in the compiled body.

### Loading one block ahead makes the gate/up kernel faster

A local copy (`bench/exp906_pipe_local.hip.h`) issues the next block's weight loads before the current
block's products. The arithmetic and its order are unchanged and the results are identical.

| Gate/up format | Production | Pipelined copy | Gain |
|---|---|---|---|
| IQ3_XXS | 95.5 us | 90.7 us | 5.0% |
| IQ3_S | about 102 us | about 95 us | 6.8% |
| IQ2_S | about 98.8 us | about 86 us | 13% |

This is a measurement in the test program only. It is not in the engine and has not been checked for
perplexity or end-to-end decode speed.

## Steps so far

| Step | What it did | Outcome |
|---|---|---|
| 1 | Test program written | Built on the second attempt; crashed in its table load (a design error in the plan) |
| 1b | Table load rewritten | Build passed; job could not start (56 GB memory gate) |
| 1c | Job submitted without profile | Ran; 4 of 12 checks failed (a bug in the test's own IQ3 reference) |
| 1d | Reference fixed | Not run: the plan was described but not saved; the executor repeated 1c |
| 1d (reissued) | Reference fixed | Pass: production kernels correct on all five formats |
| 2 | Wave64 kernels measured | Wrong on all five formats |
| 3 | Wave64 kernels timed | Timings taken, later shown to be misleading (the kernels were wrong) |
| 4 | Wide loads replaced by 4-byte loads | No change: wide loads were not the cause |
| 5 | Lane broadcast removed | No change: not the cause by itself |
| 6 | Out-of-bounds loop fixed | Wave64 copy correct |
| 7 | Lane broadcast restored | Wrong again: the broadcast is a second bug |
| 8 | Broadcast replaced | Correct on all five formats |
| 9 | Interleaved timing added | Wave64 copy slower or equal everywhere |
| 10 | Compiler resource figures | No register, spill or shared-memory limit |
| 11 | Instruction counts | Narrow dependent loads with many waits |
| 12 | Pipelined gate/up copy | Correct, 5% to 13% faster |
| 13 | Pipelined down copy (planned) | Not yet run |

## Open questions

- Why does a kernel's time depend on what ran before it, and which state matches real decode?
- Does the pipelining add registers or spills? Not measured.
- Would loading two blocks ahead help more than one?
- Does the gain hold with real model weights, in the engine, and under the perplexity gate?
- The test covers groups of 2 entries only; the 8-entry kernel version (groups of 5 or more entries)
  and the 16-lane option are unchecked.

## Next

1. Step 13: the same load pipeline for the down kernel, then measure.
2. If it holds: try a two-block lookahead on gate/up.
3. Then port the pipelined loops into the engine behind a switch and run the engine's own gates
   (perplexity within 0.3%, paired decode timings).
