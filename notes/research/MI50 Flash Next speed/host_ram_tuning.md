# Host / RAM tuning for Qwen3.8-Flash-Next on 2x MI50 (gfx906) — exactness-first queue

Research date 2026-11-25. **No GPU was used and no Strata source was modified by the authoring agent.**
Companions: `other_engines.md` (§8–10), `basalt_portability.md` (§2.4, §2.7), `basalt_ideas_queue.md`,
`flashnext_hotspots.md`. All line citations below are to the local read-only checkout
`/root/gfx-build/portfolio/mi50-strata/` and to the live config `/root/strata-ab/configs/flashnext-fast-kernels.json`.

---

## 0. Read the timing line correctly before spending restarts

`STRATA_DECODE_TIMING=1` is already in the config. The printed shape is defined at
`src/program/generate.cpp:19552-19580`; the live log format is, e.g.
`strata decode timing: 283 windows ... 32.17 ms/window = verify 32.17 (GPU-reach wait 26.08 + per-layer host 2.89 [plan 0.14 actq 0.10 jobs 0.02 CPU 2.66] + stage 0.50); per layer-window: CPU experts 0.19 (0.20 entries), VRAM hits 20.41, PCIe 0.01; adapt wait 0.00 join 0.00, 2.8 swaps/window`

- **GPU-reach wait is host-idle, not GPU-idle.** `ms_wait` is accumulated at
  `src/core/verify.cpp:3440-3535` around `while (*seq < want) { strata_cpu_pause(); ... }`:
  the *host* spins waiting for the GPU's per-layer doorbell. In the owner's 44.30 ms window,
  26.58 ms (60%) is the host waiting for the GPU; host thread placement can only change how
  fast the spin loop notices progress, not the GPU work itself.
- The GPU-waiting-for-host part is `per-layer host` + `stage` (10.31 + 0.69 ms in the owner's
  line, ~25%), plus any GPU work that can be overlapped with the CPU pool. A host knob worth
  keeping must move one of *those* numbers, or shorten the GPU critical path (second stream,
  fewer host copies the GPU waits on).
- The live log also shows only **0.19–0.23 CPU expert entries per layer-window** and
  **98.8–99.0% cache hits**, so the CPU pool is barely on the critical path. Pure pool-worker
  tuning is therefore a low-upside arm here; rank it below overlap/copy-path arms.
- **Adaptive cadence is already counted in windows, not wall clock**: `adapt_iv(rounds)` at
  `generate.cpp:891` is driven by verify-round counters (`generate.cpp:18516`, `:19374`,
  `:21235`; batch path `:14328`). Basalt's "count windows" idea needs no port. Changing
  `--adapt-every`/`--adapt-swaps` would change expert residency and therefore CPU-vs-GPU
  rounding — it is **not** an exactness-safe arm (see §5).

---

## 1. Exact knob inventory (source + docs; `--help` is incomplete)

`--adapt-every`, `--adapt-decay`, `--adapt-swaps`, `--pcie-frac` and `--pcie-mode` are accepted by
the parser (`generate.cpp:3590-3592`, `:3601`, `:3718`) but are **not printed in `--help`**; the
authoritative descriptions are in `docs/DETAILS.md` and `docs/AMD_HIP.md`. "Exact" below means
"does not change the arithmetic/tokens by construction" — every arm still gets the hash gate in §4.

### Adaptive tier

| Setting | Default | Meaning / applies-to | Exactness |
|---|---|---|---|
| `--adapt-every N` | 4 rounds (=verify windows); 0 = static | swap round cadence (`generate.cpp:887-891`) | **No**: placement changes CPU/GPU paths; docs require `--adapt-swaps 0` for byte-identical repeats (`DETAILS.md:346-350`) |
| `--adapt-swaps N` | 96 | max swaps per round (`:923`) | **No** (same reason) |
| `--adapt-decay F` | 0.7 | multiply routing counts after each round (`:892`) | **No** |
| `--adapt-min-gain F` | 1.5 | decayed-count advantage needed to swap (`:895`) | **No** |
| `--adapt-async 0\|1`, `STRATA_ADAPT_ASYNC` | 0; auto-decide only on CUDA one-GPU arena (`:896-901`, `:10277-10297`) | swaps between windows on a helper thread | **No** — help says "Not bit-exact run to run" (`:1304-1309`); *also refused on this config*: layer split with arena (`:10306`) and `--pipeline-windows 2` (`:10307`) |
| `STRATA_ADAPT_NOWAIT` | 0 | window starts before swaps land (`:1970-1974`) | residency timing risk; pipeline not lagged (`:1980`) |
| `STRATA_ADAPT_LAG` | 1 (2 opt-in) | take swaps only when N windows old; CUDA | not queued |
| `STRATA_ADAPT_OVERLAP` | off | copies land while next window runs; **never on a layer split** (`DETAILS.md:1074`) | gated off here |
| `STRATA_ADAPT_FETCH` / `_MIN` / `_MARGIN` | 0 / 1 / 0.5 | PCIe share also admits into VRAM tier; CUDA one-GPU serial only (`DETAILS.md:1076`) | gated off here |
| `STRATA_ADAPT_EVICT_SYNC` | on | tier waits for its copies at eviction (`:2013-2016`) | residency timing risk |
| `STRATA_ADAPT_JOB_CPU`, `_CALLBACK_WARMUP`, `_SIGNAL`, `_PICK_INLINE`, `_ASYNC_WAIT`, `_ASYNC_BATCH` | unset / on (Linux) / copy (Linux) / on / on / 0 | thread and stream plumbing for the tier (`:2168-2171`, `:7782-7786`, `:12957-12980`, `:13403-13405`) | plumbing; `_CALLBACK_WARMUP` already on |
| `STRATA_RAM_ADAPT=n` | off | RAM copy follows conversation; one GPU (`DETAILS.md:260-265`) | placement change |
| `STRATA_EXCHANGE_ROTATE=1` | **off** | swap evicted blob's buffer ownership instead of a host `memcpy` (`docs/EXCHANGE_ROTATION.md:11-29`) | **Yes** — byte-preservation tests and 1,024/1,024 identical output ids (`:95-113`, `:148-204`) |

### Pinned / transfer

| Setting | Default | Meaning / applies-to | Exactness |
|---|---|---|---|
| `GPU_PINNED_MIN_XFER_SIZE` | **1000000**, already set in config; Strata does `setenv(...,"1000000",0)` so an explicit value wins (`generate.cpp:3321`) | External HIP/ROCr runtime variable (not a Strata flag). Community workaround for pageable-transfer stalls: RX 6800 used 1048576 (`AMD_HIP.md:383`, `TROUBLESHOOTING.md:345`). Public HIP env docs do not define its unit; Strata's comment says MiB. | bytes unchanged, but **do not tune blindly** — undocumented unit and already set |
| `STRATA_ARENA_PIN_GIB` | unset → **whole arena pinned on Linux**; 8 GiB cap only under WDDM multi-GPU (`generate.cpp:7560-7570`) | caps page-locked GiB; `0` explicitly means whole arena | same bytes; no-op on this Linux box |
| `STRATA_ARENA_TRIM` / `STRATA_ARENA_LOCK` | **3700,2700 / 0**, already set | hand RAM of VRAM-held experts back to OS; lock is on by default with trim (`generate.cpp:7670-7703`, `:11151`, `expert_source.cpp:6715-6747`) | already tuned for 2x MI50; host RAM only |
| `STRATA_PIN_BY_NEED` / `STRATA_STAGE_PIN` / `STRATA_UMA_REGISTER` | off / off (keep off) / off on UMA | Windows pin-by-rank; stage-buffer pinning (an earlier release corrupted IQ3_S with it: `DETAILS.md:1077`) | not applicable / unsafe |
| `--mmap-experts`, `--resident-experts`, `--resident-cpu-experts`, `--shared-expert-arena`, `--ram-keep-gib W` | off, off, off, none, 0 | expert source and RAM budget (`DETAILS.md:249-282`) | same placement → same bytes, but interacts with PCIe share; separate A/B (`flashnext-mmap.json` already exists) |

### CPU pool worker / thread placement

| Setting | Default here | Meaning | Exactness |
|---|---|---|---|
| `--pool-workers N` | 0 → **11 workers** (container CPUs 14–25 = 12 logical, host on 14, workers 15–25; `--help` `generate.cpp:1251-1254`; init `:7798-7804`) | worker count; explicit value used as given | **Yes** — per-row arithmetic unchanged |
| `--pool-tasks N` | 0 → `3*(workers + host)` = **36** (`:7802`) | target row tasks per GU/Down phase (`DETAILS.md:1198-1201`) | **Yes** — task boundaries only |
| `--no-host-worker` | off | host thread stops joining the drain (`:1248-1250`, `:7799`) | **Yes** — engine A/B arm, threads only |
| `--host-core first\|last\|sibling` | first (CPU 14) | host thread's core (`:1257-1263`) | **Yes** — threads only (`DETAILS.md:1097` documents the Windows gain) |
| `--pool-cores LIST` | off | explicit worker CPUs (`:1264-1270`) | **Yes** — "moves threads only and never changes a result" (`DETAILS.md:1244`) |
| `--aux-cpus off\|auto\|LIST` | **off** | helper threads on spare CPUs (`:1271-1277`, `DETAILS.md:1247-1258`) | **Yes**, but **no-op here**: host 14 + workers 15–25 already use all 12 container CPUs |
| `--pool-affinity all\|auto\|p-cores\|measure` | all | worker affinity (`:1278-1282`) | **Yes**; not hybrid here |
| `STRATA_NUMA_POOL` | off here (unbalanced 10/2 slice; live log) | split pool across 2 NUMA nodes (`DETAILS.md:1203-1217`) | placement only |

### PCIe share

| Setting | Default | Meaning | Exactness |
|---|---|---|---|
| `--pcie-frac F` | unset → native-pack start ~0.55 adjusted by the H2D probe (`generate.cpp:4720-4771`); `DETAILS.md:144` | share of missed experts read by GPU over PCIe while CPU does the rest | **No**: "Output changes in the last bits" (`DETAILS.md:1051`); `--pcie-frac 0` is in the byte-identical recipe (`:349-350`) |
| `--pcie-mode auto\|dma\|kernel\|direct` | auto (`:884`, `:3601`) | copy path; bound to the share | not queued |
| `STRATA_PCIE_FRAC_DEFAULT` | `old` on HIP/gfx906 (auto only via opt-in) | start/refinement rule | **No** (same bit-level caveat) |
| `STRATA_PCIE_AUTO_SPLIT`, `_SHARE_MAX`, `_K_RULE`, `_BALANCE`, `_START`, `_AUTO_CANON` | off/old, CUDA or gfx12-gated | stage-wise share refinement (`DETAILS.md:1051`, `:1078`, `:12764-12770`) | **No** or gated off here |

### CPU fallback / shared-expert stream

| Setting | Default | Meaning | Exactness |
|---|---|---|---|
| `--no-pool`, `--gpu-only-full` | off | GPU-only floor / true GPU floor measurement (`generate.cpp:1192`, `:1199-1202`) | **No** — different arithmetic path; diagnostics only |
| `--cpu-oracle-q8-0`, `--expert-cache-cpu-order` | off | pinned CPU quant/dot; GPU reduction matching CPU order (`:1072`, `:1081`) | **No** — rounding/order changes |
| `STRATA_SH_STREAM` | **off on HIP/gfx906** (`src/core/verify.cpp:348-367`) | shared expert on its own stream, forked after the pool doorbell | **Yes**: "Output is identical" (`AMD_HIP.md:270`), gfx1151 ids identical |
| `STRATA_HIP_ADAPT_KERNEL_COPY=1` | off | adaptive swaps by kernel instead of SDMA; gfx1030 hang workaround (`AMD_HIP.md:273`) | **Yes** — same bytes, different engine |

---

## 2. What `flashnext-fast-kernels.json` already has vs what is untested here

**Already set (host/RAM-relevant):** `GPU_PINNED_MIN_XFER_SIZE=1000000`, `STRATA_ARENA_TRIM=3700,2700`,
`STRATA_ARENA_LOCK=0`, `STRATA_SPLIT_MTP_BATCH=1`, `STRATA_DECODE_TIMING=1`;
`--expert-cache auto`, `--expert-profile /src/data/expert-profile.bin`, `--prefill auto`,
`--pipeline-windows 2`, `--prefill-pipe 512`, `--kv fp16 --kv-resident 32768`,
`--conversation-cache-mib 98304 / --slots 8 / --min-free-mib 4096 / --min-tokens 4096`,
`--spec 2 --spec-min-p 0.5 --lookup-chain 3 --mtp-draft-vocab ...`. Many exact kernel env flags
(`STRATA_EXP_*`, `STRATA_IQ_MMVQ_*`, `STRATA_GR906`, …) are also already set.
Note: `--route-tail-skip 0` is set here (`STRATA_ROUTE_TAIL_SKIP=0`), i.e. that lossy default is off.

**Untested on this box (from the research notes):** every pool-thread arm (`--pool-workers`,
`--pool-tasks`, `--no-host-worker`, `--host-core`, `--pool-cores`, `--aux-cpus`),
`STRATA_SH_STREAM`, `STRATA_EXCHANGE_ROTATE`, `STRATA_HIP_ADAPT_KERNEL_COPY`,
`STRATA_ARENA_PIN_GIB` (no-op on Linux), `STRATA_PIN_BY_NEED` (Windows only), the `STRATA_ADAPT_*`
plumbing env vars, and every PCIe-share knob (all excluded for exactness). `--adapt-every 1` was
*proposed* in `basalt_ideas_queue.md` E2 but is not in any config and is rejected in §5.

**Outside the config:** `/etc/default/strata-flashnext` also supplies `EXTRA_DOCKER` with the
Part-8 binary bind mount, `-e STRATA_PIPELINE_PENALTIES=1`, park mount and nofile limit, and
`PUBLISH=0.0.0.0:8000` (container 8080). The queue changes **only `CFG`** and snapshots/restores
the whole file. `model_name` for the baseline is `flashnext-fast-kernels-ab` (alias
`qwen3.8-flash-next-iq3s`), so the existing `/tmp/opencode/flash_pen_bench.py`, which hardcodes
`qwen3.8-flash-next-iq3s-abliterated`, would fail against this config; the queue's helper discovers
the model id from `/v1/models` instead (`serve/server.py:8160-8169`, `:9712-9714`).

---

## 3. Ranked A/B queue

Script: `/root/gfx-build/strata-scratch/prof/host-ab-queue.sh` (**not run by the authoring agent**).
It copies `flashnext-fast-kernels.json` to `host-ab-*.json` in `/root/strata-ab/configs/` (required
by the `/cfg` bind mount), asserts each arm differs in exactly **one** setting, and runs
`00-baseline` → arms → `99-baseline-end`. The two baselines give the A/A noise floor. Every
arm restarts the service, waits for `/v1/models` (`status.value == loaded`, max 90×5 s), runs
3×256-token short greedy requests then one 180,000-char (~57k-token) prompt, and logs short/long
decode, TTFT, prefill, `sha256` of the generated text and the recent engine startup/timing lines.

| Rank | Arm (one change vs baseline) | Mechanism / why now | Expected gain (unverified here) | Exactness risk = 0, why | Gate / kill |
|---|---|---|---|---|---|
| 1 | `STRATA_SH_STREAM=1` | Shared-expert fork on a second stream after the CPU doorbell; can shorten the GPU critical path behind the 26.58 ms host wait. Off by default on HIP. | gfx1030 Win: 42.5→56.4 t/s (+32%); gfx1201 R9700: 62.9→43.4 (−31%); gfx1151 Linux +1.8/+6.7% (`AMD_HIP.md:270,275-281`, `verify.cpp:348-367`). gfx906 unknown — high variance, high information. | Docs say output identical; gfx1151 A/B "ids identical". | Greedy hash == baseline on short+long; no HIP graph fault with `--kv-resident` + layer split (RX 6900 Linux case served fine, Windows faulted — `AMD_HIP.md:283-292`). Keep only if short and 57k both ≥3% better. |
| 2 | `STRATA_EXCHANGE_ROTATE=1` | Tier swap hands buffer ownership over instead of copying the evicted blob in host RAM; removes host bytes that GPU transfers wait on. Applies only if complement fully pinned+GPU-mapped (Linux default). | CUDA RTX PRO 6000: 104.9→113.4 t/s (+8%) with 5.26 GB memcpy avoided; 23-turn agent 147.8→175.2 (`EXCHANGE_ROTATION.md:95-97,172-175`). Untested on Linux/AMD/layer split. | Byte-preservation tests; 1,024/1,024 identical output IDs (`:135-139`, `:148-204`). | Require startup line `FileExpertSource: exchange buffer rotation enabled`; without it the arm is a **no-op**, not a win. Hash gate; short may be neutral (few swaps in 256 tokens) — judge on 57k and on the engine's `adapt wait/swaps` line. |
| 3 | `--no-host-worker` | Frees the host core (CPU 14) from draining CPU experts so the `while (*seq < want)` doorbell spin reacts sooner; directly targets the 26.58 ms host-spin component. | 0–5% (no local measurement); engine documents it as the five-worker comparison arm. | Moves threads only; per-row arithmetic unchanged. | Hash gate; compare `GPU-reach wait` and `CPU` subcomponents in the timing line, not just tok/s. Keep only with ≥3% on both benchmarks. |
| 4 | `--pool-workers 10` | 11 workers on 12 CPUs + host drain (12 effective) → 10 workers + host (11 effective); less contention with the host spin and driver threads. | 0–5%; large gains reported on other CPUs (e.g. 9→19 workers +15%, `DETAILS.md:1549`) but here CPU entries are ~0.2/layer-window, so upside is small. | Worker count changes partition, not per-row math. | Hash gate; startup line must show `CPU pool: 10 workers`. |
| 5 | `--pool-tasks 192` | More row tasks per GU/Down phase reduces imbalance across the 11 workers (default 36). | 0–4%; docs explicitly say compare against 0 (`DETAILS.md:1198-1201`). | Task granularity only. | Hash gate; keep only if `per-layer host` falls and tok/s improves on both lengths. |
| 6 | `--host-core last` | Move host spin from CPU 14 to CPU 25, workers to 14–24; if GPU interrupts land on 14, removes spin/interrupt contention. | Windows layer-split: ±6% swing → steady and +8% (`DETAILS.md:1097,1440`); Linux unmeasured. | Moves threads only. | Hash gate; require startup line `host on 25`. Drop if variance does not improve. |
| 7 | `--pool-workers 12` | Bracket the other direction: all 12 container CPUs become workers, host still drains (13 effective). Expected **negative** (spinning workers without a core). Useful to prove the sweep's shape. | likely −0–5% | Worker count only. | Hash gate; do not keep; use it to validate the measurement's sensitivity. |
| 8 | `STRATA_HIP_ADAPT_KERNEL_COPY=1` | Adaptive swaps via a kernel instead of SDMA; tests whether the copy engine's doorbell is part of the wait. | 0 or negative on gfx906 (gfx1030 hang workaround, `AMD_HIP.md:273`). | Same bytes copied via a different engine. | Hash gate; keep only with a clear ≥3% gain and no new warnings. |
| C | `00-baseline` / `99-baseline-end` | Zero changes; A/A noise floor and drift check. | n/a | n/a | If the two baseline hashes or tok/s differ materially, the box is noisy — re-run before believing any arm. |

The script's arm list is in ranked order in its embedded `ARMS` table. To interleave a baseline
between every arm (slower but better), duplicate the `00-baseline` row; each row still changes at
most one setting.

---

## 4. Gates and acceptance (quality loss must be zero)

1. **Readiness/startup**: `/v1/models` must list `flashnext-fast-kernels-ab` as `loaded`; record
   `CPU pool: N workers`, `CPU workers on ... host on ...`, `STRATA_ARENA_PIN_GIB` /
   `exchange buffer rotation` lines. An arm that fails to start or is a documented no-op is
   discarded, never counted as a regression or a win.
2. **Exactness (hard gate)**: compare the `sha256=` values emitted for the 3 short prompts and
   the 57k prompt against **both** baseline runs. All must match. The arms in §3 are
   output-preserving by construction (thread placement, buffer ownership, copy engine, second
   stream), so a mismatch means a bug or an A/A noise problem — reject the arm. If the two
   baselines themselves disagree, add two more fixed greedy prompts and require the arm to match
   the majority/A-A-consistent hash set; do not relax the requirement to "similar text".
3. **Quality gates beyond hashes**: PPL within 0.3% of 10.4986 and MTP acceptance not lower
   (the standing gate from `basalt_ideas_queue.md:12`); no new "rolled back" or chain-late
   regressions in the `strata pipeline` line; greedy on code/prose/57k unchanged.
4. **Performance gate to keep an arm**: ≥3% decode improvement on **both** short and 57k, or
   ≥2% short with ≥0% at 57k; TTFT/prefill not worse by >2%; no drop in cache hit rate; no new
   `verify: ... failed` / GPU-reset messages. Confirm the engine timing line moved in the
   predicted component (e.g. arms 3–6 should lower `per-layer host`/`CPU`, arm 1 should lower
   the wait or `stage`).
5. **Rollback**: unconditional `trap` in the script restores `/etc/default/strata-flashnext`
   byte-for-byte from `host-ab/default-<stamp>.bak` and restarts the service with the original
   CFG on EXIT, INT or TERM. Results in `host-ab/results-<stamp>.tsv`, full logs in
   `host-ab/logs-<stamp>/`. The config copies in `/root/strata-ab/configs/` are left in place
   for reproducibility; remove them only after the owner accepts/rejects the arms.

---

## 5. Ideas deliberately NOT queued (exactness or gating reasons)

- **`--adapt-every 1` / `--adapt-decay` / `--adapt-swaps`** (proposed in `basalt_ideas_queue.md` E2):
  Strata's docs put `--adapt-swaps 0` in the byte-identical recipe (`DETAILS.md:346-350`) because
  placement decides whether a row is rounded on CPU or GPU. Not zero risk; diagnostic only.
- **`--adapt-async 1`**: help says "Not bit-exact run to run" (`generate.cpp:1304-1309`), and the
  engine refuses it here — layer split with arena (`:10306`) and `--pipeline-windows 2` (`:10307`).
  The 3060 +13% result from `other_engines.md` §9.3 does not apply to this config.
- **`--pcie-frac F` / `STRATA_PCIE_FRAC_DEFAULT` / `_AUTO_SPLIT` / `_BALANCE`**: last-bit output
  changes (`DETAILS.md:1051`); excluded from a zero-exactness queue.
- **`STRATA_ADAPT_NOWAIT`, `_LAG`, `_OVERLAP`, `_FETCH`, `_EVICT_SYNC`**: residency timing or
  CUDA/one-GPU/one-card gating (`DETAILS.md:1074-1078`, `generate.cpp:1970-2016`); `OVERLAP`
  explicitly "never on a layer split".
- **`GPU_PINNED_MIN_XFER_SIZE` retune**: already 1000000 in the config, HIP runtime variable with
  no documented unit; changing it without a local measurement is not a controlled A/B.
- **`STRATA_ARENA_PIN_GIB`**: Linux already pins the whole arena (`generate.cpp:7564-7570`), so
  any value other than 0/unset only *reduces* pinning.
- **`--aux-cpus auto`**: host CPU 14 + workers 15–25 occupy all 12 container CPUs; docs say
  "when no CPU is spare the feature does nothing". Pure no-op here.
- **`--no-pool`, `--gpu-only-full`, `--cpu-oracle-q8-0`, `--expert-cache-cpu-order`**: different
  arithmetic/quant path; useful as *diagnostic floors*, not as keepable arms.
- **Next-chunk n-gram/PLE prefetch** (Basalt +12/20/22%): Strata already issues the 16 PLE rows
  in one `PrefetchVirtualMemory` call by default; `--no-ple-prefetch` is the negative A/B arm
  (`generate.cpp:1222-1223`). There is no positive knob to A/B without source work, which is out
  of scope here.
- **Any source change**: the owner is running A/Bs; no source was touched and the GPU was not
  used by the authoring agent.

*Bottom line: host knobs can address at most the ~25% of the window where the GPU waits for the
host, plus whatever overlap/copy-path changes do to the GPU critical path. The 26.58 ms
"GPU-reach wait" is host spin waiting for the GPU (`verify.cpp:3440-3535`), so expect modest
gains from pool knobs; rank second-stream and buffer-ownership arms first.*
