# Strata vs vLLM on 2x MI50 (gfx906) - A/B report

Box: 2x Radeon Pro VII / MI50 16 GB (gfx906), both PCIe 3.0 x16 (moved 2026-10-21), NUMA node 1; LXC 12 threads
of a Xeon E5-2680 v4 (AVX2, no AVX-512), 62.5 GiB RAM, models on the Netac 2 TB NVMe. Since 2026-10-22 ~07:30 the LXC
is bound to socket 2 (cpuset 14-25, mems 1 = the GPUs' node); the runs of the 2026-10-21 night had 10 of 12 threads on
node 0.

> **Update 2026-10-22 (morning): the Strata decode numbers of the night were measured in Strata's serial loop.**
> Strata's server fills sampling fields a request leaves out from the model card (Qwen3.8 instruct: `presence_penalty 1.5`),
> and a request with a penalty decodes serially ("--pipeline-windows: a request with repetition penalties decodes
> serially"). The harness sent `temperature 0` without `presence_penalty`, so every Strata decode request had the
> penalty and the two-card pipeline off - not the plain greedy vLLM and llama.cpp got. The harness now sends
> `presence_penalty: 0` (env `PP`), and Strata was re-tuned: see "Flash-Next performance work" below. Strata's decode is
> now **40-41 tok/s at 4k** (was 35.7). Prefill, needles and the agent runs (thinking on: the model card's thinking
> sampling has no penalty) are not affected.
Power cap: **75 W per card for every run** (the user's call for tonight; set on the host). ROCm 7.14 (mixa3607
gfx906 images) for both engines unless a row says otherwise. Every number below comes from a logged run under
`gpu-tune/safe-run.sh` (80 C watchdog); raw rows in `results/<tag>.jsonl`, sensors in `results/<tag>.sensors.csv`.

## What was compared

| | vLLM (existing setup) | Strata |
|---|---|---|
| Model | Qwen3.8-27B dense, AWQ INT4 | Qwen3.8-Flash-Next 125B MoE, GSQ-RCO **IQ3_S** (ISTA-DASLab, rev ed59f920) |
| Engine | vLLM 0.30.0 KIntegrated fork, image `-pp4` (custom gfx906 kernels) | Strata main 011c9e60 (v0.2.2, engine 0.1.47), `-DSTRATA_HIP_GFX906=ON` |
| Speculation | MTP k=3 (agent profile). The DFlash2 k=7 profile (32k, no prefix cache) was **not measured** tonight: every request re-reads its whole prompt, and a 32k read passes 78 C at 75 W | MTP draft layer `--spec 4 --spec-min-p 0.5` (+ `--lookup-chain 3` in the final config) |
| Context | 204,800 (agent profile) | 204,800 |
| GPUs | TP=2 | layer split 0-26 / 27-47, `--pipeline-windows 2 --trim-stage-weights` |
| KV | int8 per token/head, + 32 GiB RAM prefix tier | int8, 32,768 cells resident + streaming |
| Concurrency | up to 4 requests | 1 request at a time (FIFO) |

The two setups run different models: that is the point of the A/B (the user's daily vLLM setup vs what Strata makes
possible on the same box). vLLM cannot run Flash-Next here (no expert offload; 55 GB of experts in 32 GB VRAM),
Strata's gfx906 build runs only the Flash-Next family.

## Method (same harness for both: `bench/abbench.py`)

- Prompts: fixed code text (vLLM's own source files) cut to exactly 4,096 / 32,768 / 131,072 / 143,360 tokens; both
  models share the tokenizer (identical merges and ids), so the counts are the same on both engines.
- Decode: prime the prompt once, then 3 streamed greedy requests of 256 tokens on the same prompt (prefix/prompt cache
  hit); decode t/s = (completion_tokens - 1) / (last - first token time), client side. Thinking off.
- Cold prefill: a unique nonce first (no cache hit), max_tokens 1, prefill t/s = prompt tokens / TTFT.
- Long reads at a fixed cap pass the 80 C watchdog, so long prompts are read in growing segments with cool-downs to 50 C
  (`SEG=k`, or `SEG_CHARS=20000` = ~5.5k tokens a read for vLLM, the hotter engine). vLLM: exact token prefixes via
  `/v1/completions` (checked against vLLM's tokenizer with `tmpl_check.py`), each segment reads only new tokens. Strata: its prompt cache checkpoints every 16-32k tokens, so segments re-read a few thousand tokens;
  `seg_correct.py` turns the engine's per-segment read rates into a cold-equivalent rate (both reported).

## Deviations and incidents (all logged in `logs/NOTES.txt`)

- 16:45 card 1 HBM sensor unreadable once -> watchdog stopped vLLM; service now stays down after such an event.
- Host guard config still lists the old PCI slots (0000:06/09); the cards are 0000:85/88 -> guard blind; caps are a
  static 75 W.
- Strata `STRATA_ARENA_MMAP=1` (the community MI50 recipe for 32 GB RAM) maps `experts.bin` UNPINNED on every start
  after the first: 32k prefill 175 s instead of 86 s. Removed; the arena is the default pinned anonymous mapping.
- The DeepSeek downloads (hf_xet, 2+ GB RAM each) slowed a Strata 143k run (voided); downloads now plain HTTP in a
  throttled systemd scope (150 MB RSS, 35% of a core, idle I/O).

## Results (75 W cap, ROCm 7.14; medians, tok/s)

| | vLLM - Qwen3.8-27B AWQ, MTP k=3 (production profile) | Strata - Qwen3.8-Flash-Next 125B IQ3_S, MTP | llama.cpp - Qwen3.6-35B-A3B UD-Q4_K_XL, MTP (extra) |
|---|---:|---:|---:|
| Decode, 4k context | 51.4 (50.9 / 51.5 / 51.4) | **40.9** (v2, 10 runs 35.0-43.3; night: 35.7 serial) | **63.7** |
| Decode, 32k context | 49.2 (49.2 / 49.5 / 48.5) | 37.8 (v2: 36.4 / 38.1 / 37.8; night 35.2-37.1) | **53.9** |
| Decode, 128k context | 33.2 (32.3 / 34.1 / 33.2) | **35.5** (v2: 28.9 / 35.5 / 36.2; night 35.9) | - |
| Cold prefill, 32k | 203 (204 / 202 / 203; segmented - a straight read passes 78 C) | 355-382 (straight reads) | **755** straight (636-642 segmented) |
| Cold prefill, ~131k | 117 (1,120 s, 25 exact-prefix segments) | **351** cold-equivalent (321 raw, 4 segments) | - |
| 32k needle (depth 0.4 / 0.7) | PASS / PASS | PASS / PASS | PASS (0.4) |
| Agent tasks, opencode 1.19.3 (5 repos) | **5 / 5**: 66, 38, 36, 44, 168 s (352 s) | **5 / 5** v2: 87, 90, 75, 73, 167 s (492 s; night: 115, 141, 168, 104, 161 = 689 s) | **5 / 5**: 31, 25, 26, 224, 125 s |
| Card 1 junction during long reads at 75 W | straight 32k read passes 78 C in ~2 min; tripped the 80 C watchdog twice (21:33, 21:57) | 86-92 s 32k reads peak 71 C | 43 s 32k read peaks 65 C |
| Concurrent requests | 4 | 1 (FIFO) | 4 slots |
| Model | 27B dense, all in VRAM | 125B MoE: 12,506 of 24,576 experts in VRAM, rest in 47 GiB pinned RAM | 35B MoE (3B active), all in VRAM |

Agent-time breakdown, Strata (engine log, 39 requests): 79% of prompt tokens reused; 74,500 new tokens read in 463 s
(short reads are slow: 100-160 tok/s) and 6,538 tokens generated at 32.6 tok/s. Each task's first request re-read
opencode's ~7.4k-token system prompt from scratch (45-72 s): Strata keeps one conversation's cache, vLLM's prefix cache
(GPU + 32 GiB RAM tier) keeps the system prompt across sessions. That, plus ~50 vs ~33 tok/s decode, is the gap.
With the v2 config (`--spec 2`) the same five tasks take 492 s instead of 689 s (vLLM: 352 s); the per-session
system-prompt re-read is still there.

Prefill rate by depth (tok/s; vLLM from the 131k read's 25 segments, Strata from its engine log per segment):
vLLM 254 (0-6k), 207 (11-17k), 155 (23-28k), 135 (45-51k), 107 (74-80k), ~80 (beyond 100k);
Strata 375 (0-35k), 364 (33-70k), 345 (66-104k), 317 (98-131k). Flash-Next's hybrid layers keep the read flat; the
27B's full attention makes vLLM's fall with depth - at agent-length contexts Strata reads the prompt 3x faster.

Strata tuning arms (each a fresh engine, decode 4k / 32k x3, prefill 32k x2; downloads running, so prefill +-10%):

| Arm | decode 4k | decode 32k | prefill 32k | verdict |
|---|---:|---:|---:|---|
| S3 base (`--pcie-frac 0`, pinned arena) | 35.7 | 35.2 | 355 | reference |
| S4 `--lookup-chain 3` | 34.8 | 35.5 | 309 | same decode on prose; kept for code edits (copies) |
| S5 `--prefill auto:16384` | 34.2 | 32.9 | 310 | **rejected**: one decode collapsed to 5.8 t/s (VRAM too full, #2065) |
| S6 `--pcie-frac` default (auto) | 35.6 | 37.0 | 367 | kept |
| S7 gfx906 attention opt-ins + `GR_SPLIT` | 35.9 | 31.9 | 381 | not kept (mixed; GR_SPLIT is not bitwise) |

Final Strata config of the night: `configs/strata-iq3s-2gpu-final.json` = base + pcie auto + lookup-chain 3
(superseded by `strata-iq3s-2gpu-final-v2.json`, below).

## Flash-Next performance work (2026-10-22 morning; target 40+ tok/s)

All arms: IQ3_S unless named, 75 W, cpuset on node 1, a fresh engine per arm, 4k-context greedy decode x5 (256 tokens,
`presence_penalty 0`), `STRATA_DECODE_TIMING=1` (host-side timers only). Run-to-run spread is +-10%, so only steps
well above that count. Logs: `logs/screen-{G,H,I}.log`, engine logs `logs/strata-engine.log.<arm>`.

| Arm | decode 4k (median, runs) | what the engine log shows |
|---|---:|---|
| G0 night config, old request (penalty -> serial loop) | 37.25 | same engine as the next row |
| G0 night config, plain greedy (pipelined decode on) | 36.41 | windows 58-65 ms; the pipeline's guess held in 21-32 of ~120 windows |
| G1 drafter on card 0 (`STRATA_MTP_STAGE0=1`, +21% on 2x R9700) | 30.66 | rejected: card 0 already runs the longer stage |
| G2 hyper-connections read as Q8_0 (`STRATA_HC_Q8=1`) | 35.55 | no change: that read is latency-bound, not byte-bound |
| G3 the 11 exact decode switches of gfx1151 | 33.80 | rejected |
| G4 / H5 `--spec 3` | 38.81 / 39.37 | guess holds in ~40% |
| H1 `--spec 3`, serial loop | 37.46 | |
| H3 `--spec 3`, speculation gate 0.5 | 38.73 | fewer guesses, same speed |
| **H4 / I0 `--spec 2`** | **41.23 / 40.07** (10 runs: 35.0-43.3, median 40.9) | windows ~40 ms, guess holds in ~60%: both cards overlap |
| I0 `--spec 2`, 32k context | 37.76 (36.4 / 38.1 / 37.8) | |
| I1 `--spec 2` + persistent hyper-connection kernel (new, below) | 39.37 (32k: 39.34) | neutral within noise |
| I2 / I3 `--spec 2`, layer split 25 / 29 | 39.04 / 38.28 | keep 27 |
| I4 `--spec 2`, **IQ3_XXS** file | **42.46** (40.2-43.3) | fastest, but see below |
| X1 IQ3_XXS, night config (serial) | 35.6 (32k 35.0) | |

Why `--spec 2`: with two cards the engine runs window K+1 on card 0 while card 1 verifies window K, on the guess
that K is accepted whole. Fewer drafts per window make that guess hold more often (60% at spec 2, ~40% at 3, ~25% at
4), and a held guess saves ~20 ms of a ~60 ms window. **New config: `configs/strata-iq3s-2gpu-final-v2.json`** (=
night config + `--spec 2`; `serve-strata.sh` default).

What does not help on gfx906 (measured): launch overhead - 384 extra empty graph nodes per window cost ~1-3 us each
(H2), so fusing kernels for launch count alone gains little; the time is inside ~30 small latency-bound kernels per
layer at 2-3 tokens. A window at spec 2 reads ~6 GB of weights over both cards (3.6 GB dense + 0.5 GB head + the
routed experts; ~8 ms at HBM speed) and takes ~40 ms.

**IQ3_XXS** (downloaded, SHA-256 verified; its shard 2 is byte-identical to IQ3_S's, hard-linked): 42.5 tok/s, the
fastest and steadiest arm - but despite the name, most of its experts are 2-bit (gate/up IQ2_XS / IQ2_XXS / IQ2_S in
29 of 48 layers, down Q2_0 in 30 layers; the IQ3_S file has 2-bit gate/up in 20 layers and Q2_0 down in 9). The brief
said no drop to IQ1/IQ2 without asking, so it is **not** the default: `configs/strata-iq3xxs-spec2.json` if you want it.

**New gfx906 kernel path: the persistent hyper-connection read.** Strata has a one-kernel version of the read
(norm + down + up with two grid barriers, `STRATA_HC_PERSIST=1`) that refuses any card without 32-lane waves. Every lane
group it reduces over is narrower than a wave (32-lane sums, 16-lane row dots, thread pairs), so it is correct on wave64
as written: `build/gfx906-hc-persist-w64.patch` lets gfx906 take it (its start-up check still compares it with the
default read per token count). `hc_persist_parity` on an MI50: PASS for T = 1-8 (max relative difference 3.1e-7, two
runs bitwise equal, 80 blocks resident on 60 CUs). `build/hcp_bench.cpp` (13.2 MB of weights from HBM): T=1 57.6 -> 55.3 us,
T=2 77.3 -> 69.9, T=3 91.9 -> 76.5 (x1.20), T=4 105.9 -> 87.6 (x1.21). ~96 reads per window -> ~1.5 ms (3-4%), below this
box's noise end to end (I1). Opt-in: image `strata-gfx906:0.1.47-011c9e6-hcp64` + `"env": {"STRATA_HC_PERSIST": "1"}`.
Both reads still run at 140-240 GB/s against a 16.5 us bandwidth floor: a gfx906-specific read with more bytes in flight
per CU is the next kernel lever (~5 ms per window at best).

## Push toward 70 tok/s (2026-10-22 afternoon)

**What limits decode on this box: the 75 W cap.** The sensor logs of every decode run show the cores at a median
~860-1,100 MHz of 1,700 (e.g. spec-2 runs: card 0 962-1,100, card 1 858-934 MHz), junction <= 59 C. The COMPUTE power
profile is already active (it asks for >= 1,600 MHz while busy), so the firmware's power limit is what pulls the clock
down. The cards are passive; your soak at 90 W reached 87 C, so a higher fixed cap is not the answer - the host guard
(`mi50-guard`, temperature-steered caps) is, and it is blind since the slot move. The LXC's `/sys` is read-only, so only
the host can change this. Everything below is at **75 W**.

New workloads closer to agent work (512 greedy tokens, a discarded 256-token warm-up first, 3 reps):
`codegen` (write a SQLite job-queue module + tests from a spec) and `codeedit` (a 1.4k-token Python file back with
docstrings and type hints - mostly copied text).

| Config (all + EN draft vocab `--mtp-draft-vocab /src/data/draft_vocab_en.bin`) | prose 4k | codegen | codeedit |
|---|---:|---:|---:|
| IQ3_S `--spec 3`, `--kv-resident 16384` (E1 / F4) | 39.9 / 39.1 | 51.0 / 50.6 | 50.7 / 57.3 |
| IQ3_XXS `--spec 3`, kv16 (E3 / F3) | 43.2 / 41.7 | 48.2 / 51.3 | 65.3 / 68.0 |
| IQ3_XXS same + persistent hc read (E4) | 43.3 | 49.0 | **69.8** (62.2 / 69.8 / 74.1) |
| **Q2_0** `--spec 2`, kv16 (F2 / G1 with hc read) | **52.9 / 52.1** | **56.4 / 56.2** | 68.9 / 69.1 |
| Q2_0 `--spec 3`, kv16, hc read (G4) | 47.1 | **57.5** | **72.6** (64.5 / 72.6 / 74.9) |

Why these help: `--spec 3` on code (more tokens per window, the pipeline guess still holds 85-90% on code); the EN draft
head (40.5k instead of 106k tokens: the drafter on card 1 keeps up with the pipeline more often, +3-6%); fewer resident KV
cells (16k: more VRAM for experts, fewer CPU-computed misses); **Q2_0** (all experts plain Q2_0, 1.38 MB each: 9,982
expert slots on card 0 vs 5,802 for IQ3_XXS, no lookup-table decode - its pipelined windows take 25 ms instead of 35-45).
Measured and not helpful: drafter on card 0 (Q2_0: 43.6 / 49.9 / 67.6), 4-bit draft head or projections, speculation
gate 0.1, layer split 25.

Quality (ISTA-DASLab's model card, task average vs BF16 93.12; LiveCodeBench v6 in brackets): IQ3_S 93.26 (86.86),
IQ3_XXS 92.57 (86.29), **Q2_0 89.07 (81.14)**. Q2_0 is the speed option at a real quality cost; the brief said no 2-bit
without asking, so it is **not** the default - your decision.

**Q2_0 validated** (Q2_0 `--spec 2`, EN vocab, hc read; `logs/validate-V3-q2.log`): smoke ALL OK, 32k needles PASS / PASS,
**agent tasks 5/5 in 63, 88, 94, 70, 98 s = 413 s** (IQ3_S v2 492 s, vLLM 352 s), decode after 32k **45.8** (IQ3_S 37.8),
cold 32k prefill 290 tok/s (IQ3_S 355-382). With `--kv-resident 32768` (long contexts) it keeps its speed: 51.4 / 57.3 /
70.7 (9,926 expert slots on card 0 instead of 9,982). More measured and neutral: `--spec-min-p` 0.3 / 0.7, spec 3 (code
+2%, prose -8%), drafter on card 0 (worse again).

Final builds (`configs/`, all with the EN draft vocab):

| `configs/` | file | prose 4k | codegen | codeedit | 32k decode | agent 5 tasks |
|---|---|---:|---:|---:|---:|---:|
| `flashnext-iq3s.json` (default) | IQ3_S, spec 2, kv32k | 40.7 | 50.3 | 52.1 | 37.8 (v2) | 5/5, 492 s (v2) |
| `flashnext-iq3xxs.json` | IQ3_XXS, spec 3, kv16k | 41.7-43.3 | 48.2-51.3 | 65.3-69.8 | - | - |
| `flashnext-q2_0-fast.json` | **Q2_0**, spec 2, kv32k | 48.9-51.4 | 55.9-57.4 | 70.6-71.0 | 45.8 | **5/5, 413 s** |

**Profile of the fastest build** (Q2_0, code, `STRATA_VERIFY_PROFILE`): card 0's 27 layers take 32 ms per window, card 1's
21 layers + head 29 ms; on card 0 the dense GEMVs ~8.5 ms, hyper-connection read ~6.6, routed experts ~6.2, router/plan
~2.5, waits for the host's expert plan ~2.4. Kernel work tried on top: the GEMV kernel (`native_mmvq_wave_kernel`)
now takes 1, 2 or 4 rows per wavefront (`build/gfx906-mmvq-wave-rows.patch`; bitwise identical to 1 row, checked with
`build/mmvq_r_check.cpp` on all dense formats). At 3 tokens: Q2_0 -29%, Q8_0 -49%, Q4_K -16%, IQ4_XS -4%, Q6_K no gain
(+4%, kept at 1 row) - so per format 2 / 2 / 2 / 2 / 1 by default. End to end within noise (K1 / K2: 48.9-49.3 / 55.9-57.4 /
70.6-71.0): these files' big dense matrices are Q6_K. Why the small-M GEMVs are slow here: at 3 tokens every GEMV takes
~2x its 1-token time - per token the kernel reloads the activation and scale bytes and unpacks the weights again for every
4-byte weight chunk (memory-instruction bound, 150-220 GB/s). A rework that stages the activations in LDS and unpacks a
weight chunk once for all tokens is the next kernel step (worth an estimated ~5% end to end); the bigger one is clocks.

**What 70 needs beyond this: clocks.** At 75 W the cards decode at ~0.9-1.1 GHz. With the host guard fixed (`CARDS=auto`,
`TARGET_C=76`, `HARD_C=78` in `/etc/default/mi50-guard`, then `systemctl restart mi50-guard`), the container can ask for a
higher ceiling through `/root/gfx-build/gpu-tune/max_w` while the guard keeps every sensor <= 78 C;
`bench/strata_power_ladder.sh` measures decode per ceiling. Better airflow on the passive cards (fans / shrouds) is what
would let higher power last beyond short bursts.

**Switching** (systemd in the LXC): `systemctl start strata-flashnext` stops vLLM and starts Strata (watchdog included,
build chosen in `/etc/default/strata-flashnext`: `CFG=flashnext-iq3s.json` by default); `systemctl start vllm-qwen38` switches
back. Tested both ways. vLLM stays the boot default.

## ROCm 10.1 for Strata (your question)

ROCm 10.1 userspace (mixa3607 `rocm-gfx906:10.1-complete`, HIP 7.16) works with this host's kernel driver (device query,
kernels, copies on both cards). Same Strata checkout built on it with mixa3607's `-mllvm -amdgpu-sched-strategy=max-ilp`
(`strata-gfx906:0.1.47-011c9e6-rocm10.1-maxilp`), final config, quiet box: decode 34.6 / 36.4 tok/s (4k / 32k), cold
prefill 362 tok/s - the same as the warm-cache ROCm 7.14 arms (S3 / S6: 35.6-35.7 / 35.2-37.0, 355-367). The back-to-back
7.14 arm (S9: 27.6 / 35.9, 279) ran first on a cold page cache (start 175 s vs 105 s) and is not a fair reference.
Verdict: no gain above this box's +-10% run-to-run noise; not worth moving the vLLM stack (PyTorch 2.14.1, full
rebuild + revalidation) to 10.1 for this.

## Goal models on gfx906

- **Qwen3.8-Flash-Next** (Strata): runs, numbers above. Community gfx906 build path (`-DSTRATA_HIP_GFX906=ON`) built clean
  from main (011c9e60) on the ROCm 7.14 image; smoke (tools, reasoning, en/de/ar) OK, 32k needles PASS, agent tasks 5/5.
- **DeepSeek-V4.1-Flash-1017** (Xolotl's engine, `ds41_generate`): no gfx906 support upstream (Xolotl = NVIDIA only).
  Ported here: the dense half on ggml's HIP backend (it exports ggml-cuda's API), the routed experts through Strata's
  HIP compat layer. Changes (src/Xolotl-port, `build/xolotl/PORT-NOTES.txt`): a `STRATA_GGML_HIP` CMake option
  (GGML_HIP + HIP graphs, GGML_STATIC off), ggml-hip as the dense backend, `ds41_transcode.cu` as HIP, 5 CUDA names in
  the compat header + a profiler header shim, `STRATA_DENSE=OFF` (Xolotl's WMMA Qwen3.8-27B engine), the w4a4 MMQ
  target with GGML_USE_HIP (upstream Strata #3172), and one 3-argument `__shfl_xor_sync` in Xolotl's top-k kernel
  given width 32 (two 32-lane warps per wave64). `ds41_generate` links; the GPU parity tests pass on the MI50s:
  `ptq1_0_cuda_test` (ternary dequant bit-exact, MMVQ / grouped experts within fp32 order, all 9 tier pairs) and
  `test_ds41_transcode` (11.8M values bit-exact). Model: XQ v2 (152 GB, rev 9d3c01d8, parts SHA-256 verified, joined),
  Engram = the checkpoint's shards 47/48 (203 GB, read in place through the index: no 203 GB extraction copy).
- **GLM-5.3-Flash**: skipped tonight, as asked.
- **Project Maya** (mw00): NVIDIA cc >= 7.0 + experimental ROCm 7 on RDNA3/4 only. **XeStrata** (MistVVK): SYCL/Level
  Zero, Intel first, AMD RDNA2+. Neither has a gfx906 path.

### DeepSeek-V4.1-Flash-1017 on 2x MI50 (the gfx906 port), 75 W

Runs end to end: `serve-ds41.sh` (Xolotl's server, DeepSeek tokenizer/template, DSML tool calls). Smoke (tool call,
reasoning split, en/de/ar) ALL OK. Layout: card 0 = dense half (Q8_0 re-quantized to Q6_K at load, 5.86 GB) + 607 VRAM
experts + DSpark draft (2.91 GB); card 1 = remote tier, 1,648 experts (13.65 GiB); 4,617 experts in a 40 GiB pinned RAM
arena; 9,095 from the NVMe; Engram rows read in place from the checkpoint's shards.

| | night (D1) | **2026-10-22 (D2): fused ops, LXC on node 1** |
|---|---:|---:|
| Decode after a 4k prompt (DSpark ~2.1 tokens/pass), tok/s | 2.8 / 4.4 | **7.19** (5.44 / 7.64 / 7.19) |
| Pass time | 0.5-0.76 s (dense 190-250 ms, tier 270-480) | 272-289 ms (dense 98-100, tier 152-172, draft 17) |
| Cold prompt read, 4,187 tokens, tok/s | 31 | 38.5 |

D2 = the engine rebuilt with Xolotl's two fused ggml ops (`-DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON`: the
activation rounding and the hyper-connection mix as one op each instead of chains of stock ops - their kernels use only
<= 32-lane shuffles, so they are wave64-safe) - the dense half went from ~200 to ~100 ms per pass. The tier also got
faster; the LXC moved to the GPUs' NUMA node between D1 and D2, so the ~2x is the two together, not separable.
Measured and not kept: a 48 GiB arena (+ conversation cache cut to 2 GiB) 6.90 tok/s - it only cuts the few file reads;
half of the RAM-tier misses on the CPU pool (`STRATA_TIER_BATCH_PCIE=0.5`) 4.91 - this Xeon's pool is slower than PCIe 3.0
here. **The ceiling on this box**: each token needs ~66 experts that are only in the RAM arena (~570 MB) over PCIe 3.0
(~50 ms of a ~130 ms token); the 20+ tok/s target would need ~5x less of that - more VRAM (more cards) or a PCIe 4.0
host, not a kernel. The 4090 reference box gets its 26 tok/s from 24 GB VRAM + a 60 GiB arena on PCIe 4.0.

One more fix was needed before the first request worked: Strata's MMQ copy and ggml-hip disagreed on
`ggml_backend_cuda_context`'s layout (`USE_CUDA_GRAPH`), which corrupted the heap on the first prompt batch - the
exact failure Xolotl's CMake comment describes for MSVC. It is a functional port, far from the 4090 box's 26 tok/s:
the dense half runs single-card at small M, and with 62.5 GiB of RAM only 30% of the experts sit in the arena.
Levers: dense half split over both cards, more RAM for the arena, gfx906 small-M kernels for the Q6_K dense GEMVs.

## Small-M kernels (the question in the brief)

`STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1`, 103 verify windows at 4k context (profiling on: 28 t/s instead of
~35): a window averages 3.14 tokens (2.49 accepted) and costs 44.8 ms of GPU stages on card 0 (layers 0-26) and 32.3 ms
on card 1 (layers 27-47 + head), plus 8.2 ms of MTP drafting. Card 0's share reads roughly 2.7 GB of weights per window:
~60 GB/s, about 6% of the MI50's HBM bandwidth - so yes, the gfx906 kernels underperform at small M. The time sits in
many small per-layer kernels: hyper-connection norm/down/up 7.9 ms, dense GEMVs (q/kv, out-proj, router, shared expert)
8.4 ms, resident experts 6.3 ms, waits for the CPU pool / stage hand-off ~9 ms, LM head 4.8 ms (card 1).
Would the skinny/W4 approach transfer? As an approach, yes: multi-row-per-wavefront GEMVs for M <= 8 with K-split,
activations kept in registers/LDS once per window, fused norm+GEMV - exactly the hc and dense-GEMV stages (~20-25 ms of a
~45 ms window). Not as code: Strata's weights are GGUF Q8_0 / IQ formats (and BF16 hyper-connection weights), not the
fp16 x int4 layout the skinny kernels read, so the dot products need the GGUF dequant paths. Nothing was ported.
(Update 2026-10-22: the measurements in "Flash-Next performance work" refine this - launch overhead is ~1-3 us per graph
node, so the cost is inside the small kernels; Strata's persistent hyper-connection read is now enabled on gfx906, x1.2.)

## Production since 2026-10-22 evening: Flash-Next (best quality) replaces the vLLM 27B

`strata-flashnext.service` is the primary (enabled at boot; `vllm-qwen38` disabled at boot, kept installed). Build
`configs/flashnext-iq3s-quality.json`: **IQ3_S** (the best-quality file), **fp16 KV** (the engine's own default; int8 halves the
KV memory), **exact routing** (`STRATA_ROUTE_TAIL_SKIP=0`; the default skips low-rank experts that miss VRAM, which changes
answers slightly), the exact hyper-connection read, `--spec 2` with the EN draft vocab (speculation is lossless), 204,800
context, layer split 27, image `-hcp64-wr` (its GEMV change is bitwise identical). Published like vLLM was: **LAN port 8000**
(10.10.1.114:8000, no API key); requests that still name `qwen3.8-27b` are served (answered as `qwen3.8-flash-next-iq3s`);
OpenAI and Anthropic (`/v1/messages`) endpoints checked. Validation on the running service: smoke ALL OK, 32k needles PASS / PASS,
agent tasks 5/5 (98, 84, 94, 86, 172 s = 534 s), decode 41.8 (prose 4k) / 41.4 (codegen) / 43.3 (code edit) tok/s at 75 W -
the exact settings cost ~15-20% on code against the int8 + tail-skip build. MemAvailable ~6-7 GB with the 2.34 GiB fp16 K/V
pinned. `/metrics` is Strata's JSON status, not vLLM's Prometheus text (the `vllm-stats-api` scraper on :8001 reads it).
Switch back any time: `systemctl start vllm-qwen38` (stops Strata); to make vLLM the boot default again:
`systemctl enable vllm-qwen38 && systemctl disable strata-flashnext`.

## Recommendation

1. **Keep vLLM + Qwen3.8-27B as the default for agent work** (the service that is running). On the tasks that matter
   for opencode/Hermes it is faster end to end: 5/5 agent tasks in 36-168 s vs Strata's 104-168 s, because its prefix
   cache (GPU + RAM tier) keeps the agent's system prompt across sessions and it decodes ~50 tok/s at <= 32k. It also
   serves 4 requests at once (Strata: 1).
2. **Use Strata + Flash-Next for long-context and "bigger model" work** - now with `flashnext-iq3s.json` (IQ3_S,
   `--spec 2`, EN draft vocab; `systemctl start strata-flashnext`): **~41 tok/s decode at 4k** (plain greedy, IQ3_S; the
   2-bit Q2_0 build reaches ~50 prose / ~57 codegen / ~71 code edit, see "Push toward 70 tok/s"),
   38 at 32k, 35.5 at 128k. It reads long prompts 3x faster (320-351 vs 117 tok/s at 131k: a cold 131k read is ~7 min
   instead of ~19), decodes faster than the 27B at 128k, stays cooler on long reads, and the model is a 125B MoE.
   They cannot run side by side (GPUs and ~50 GB of RAM): switch with `systemctl stop vllm-qwen38` + `serve-strata.sh`,
   and back. Clients that leave `presence_penalty` unset in non-thinking mode get the model card's 1.5 and the serial
   loop (~37 tok/s); send `presence_penalty: 0` (or set `"sampling": {"presence_penalty": 0}` in the config) for the
   pipelined decode.
3. **What would change the ranking for Strata:** a cross-session prompt cache for the agent's system prompt (the
   biggest single cost in its agent turns: 45-72 s per new session) and faster small-M kernels for its dense /
   hyper-connection GEMVs (~15% of HBM bandwidth at 2-3 tokens). The persistent hyper-connection read is now enabled
   for gfx906 (opt-in, x1.2 on that read); a gfx906-specific read with more bytes in flight is the next step.
4. **Qwen3.6-35B-A3B on llama.cpp** (installed, `serve-qwen36.sh`, port 8002) was the fastest setup on every number
   (64 / 54 tok/s decode, 755 tok/s prefill, 5/5 agent tasks, coolest) - a smaller-active MoE, so its answers need a
   quality check on your real tasks before it replaces the 27B.
5. **DeepSeek-V4.1-Flash-1017** runs on the MI50s for the first time (the gfx906 port above); with the fused ops it
   decodes ~7 tok/s (was 3-4) and reads prompts at ~39 tok/s - usable for single questions, too slow as an agent backend.
   PCIe 3.0 copies of the RAM-arena experts set its ceiling on this box (20+ tok/s is not reachable here).

Ops: the host guard is blind since the slot move (fix: `CARDS=auto` in `/etc/default/mi50-guard`); with the service's
80 C watchdog, its target should sit below 80 (e.g. `TARGET_C=76`, `HARD_C=78`), or long vLLM reads will keep tripping
the watchdog (2 thermal trips tonight at a static 75 W, plus 1 stop on an unreadable sensor at 16:45). NUMA: both GPUs are on socket 2, 10 of the LXC's 12 threads on socket 1.

## How to run each setup (only one at a time: they share the GPUs and the RAM)

| Setup | Start (stop vLLM first: `systemctl stop vllm-qwen38`) | API |
|---|---|---|
| vLLM 27B (production, starts at boot) | `systemctl start vllm-qwen38` | `:8000/v1`, model `qwen3.8-27b` (LAN) |
| Strata, Qwen3.8-Flash-Next | `systemctl start strata-flashnext` (stops vLLM; build in `/etc/default/strata-flashnext`: `flashnext-iq3s.json` default, `flashnext-iq3xxs.json`, `flashnext-q2_0-fast.json`), or by hand `/root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-strata.sh` | `127.0.0.1:8080/v1`, model `qwen3.8-flash-next-iq3s` (`-iq3xxs`, `-q2_0`) |
| DeepSeek-V4.1-Flash-1017 (gfx906 port) | `/root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-ds41.sh` (tmux) | `127.0.0.1:8161/v1`, model `deepseek-v4.1-flash-1017` |
| Qwen3.6-35B-A3B (llama.cpp) | `/root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-qwen36.sh` (tmux) | `127.0.0.1:8002/v1`, model `qwen3.6-35b-a3b` |

Back to production: stop the container (`docker stop strata-ab | ds41 | qwen36`), then `systemctl start vllm-qwen38`.
Files: models in `/root/strata-ab/models` (Flash-Next 84 GB, DeepSeek 152 GB + Engram 203 GB, Qwen3.6 23 GB), harness in
`bench/`, agent suite in `agent/`, raw results in `results/`, every incident and deviation in `logs/NOTES.txt`.
Images: `strata-gfx906:0.1.47-011c9e6` (ROCm 7.14), `-rocm10.1-maxilp`, `-hcp64` (+ the wave64 persistent hyper-connection
read and the kernel tests/benches, `build/rebuild-hcp64.sh`), `-hcp64-wr` (+ rows per wavefront in the GEMVs,
`build/rebuild-wr.sh`; what `strata-flashnext.service` runs), `opencode-agent:1.19.3`,
`mixa3607/llama.cpp-gfx906:b11669-rocm-7.14`; the DeepSeek engine is `src/Xolotl-port/build-906/ds41_generate` (run in
the 7.14 Strata image).
