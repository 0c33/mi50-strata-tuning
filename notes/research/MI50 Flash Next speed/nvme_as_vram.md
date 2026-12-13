# NVMe as GPU-addressable memory / expert-KV tier on 2x MI50 (gfx906)

Research date 2026-11-27. Read-only research: **no source was modified, no GPU job was run**.
Question: can 10-20 GB of local NVMe on a 2x MI50 16 GB / gfx906 / "ROCm 7.14" / PCIe 3.0 x16 /
1.4 TB NVMe box be used as GPU-addressable memory, or as a high-throughput expert/KV tier for
Qwen3.8-Flash-Next? Answer: **not as GPU load/store-addressable memory; yes as a DMA-fed tier,
with hard limits**. The real AMD equivalent of GPUDirect Storage exists and is called **hipFile /
AMD Infinity Storage (AIS)**; it reached GA in **ROCm 7.14 (July 2026)**. But it is a *host-issued,
kernel-orchestrated DMA* path, not GPU-initiated NVMe and not file-backed GPU virtual memory.

---

## 0. Verdict in one paragraph

- **GPU-addressable NVMe (GPU faults in pages from NVMe, or GPU issue NVMe reads itself): NO on a
  stock stack.** gfx906 has `xnack-` (local rocminfo/fieldnotes), so system-file-backed managed
  memory is unsupported; `hipMallocManaged` on GCN5 exists but without HMM/XNACK it is a host
  allocation, not a faulting GPU tier. Userspace cannot give the NVMe controller IOMMU mappings
  of VRAM pages or export NVMe BAR0 as a dma-buf through public APIs.
- **GPU-direct NVMe I/O into VRAM: YES in principle on ROCm 7.14's hipFile** (`hipFileRead()`,
  `hipFileWrite()`), provided the *host kernel* has `CONFIG_PCI_P2PDMA=y`, an amdgpu with the
  `kfd_ais_rw_file` hook (ROCm >= 7.4), O_DIRECT + ext4(data=ordered)/XFS, aligned buffers, and a
  physical-function GPU. This is a copy into a VRAM buffer, not a mapping; the GPU consumes it as
  a normal buffer afterwards. On **ROCm 7.14, `hipFileReadAsync()` explicitly uses the fallback
  path**, so overlap must be built with threads + synchronous calls (or upgrade to ROCm 10.1).
- **Practical tier on this box:** keep the hottest experts in RAM/VRAM and use the 10 GB NVMe file
  as a *bounded, prefetched tail*. Strata already has the right primitives (`--mmap-experts`,
  router-predicted `STRATA_IO_PREFETCH`, pinned arena, `--pcie-frac`, disk `park_store.hpp`). If
  the 40 GiB RAM arena is replaced by NVMe with no hot set, the per-token bytes (~0.55-0.69 GiB
  worst case at 1.44 MiB/expert) cannot be delivered at 50 tok/s on PCIe 3.0 x16; the measured
  collapse to 11-37 tok/s is exactly that arithmetic. A 10 GB tier is viable only as a hot-tail
  with ~<1-2 expert misses/layer/window and 4-layer lookahead.

---

## 1. Mechanism inventory: what exists, exact APIs, limits

| Claimed mechanism | Verdict | Exact API / doc / prerequisite |
|---|---|---|
| NVIDIA GPUDirect Storage on ROCm | Does not exist under that name; AMD equivalent is **AIS/hipFile** | [ROCm 7.14 release notes](https://rocm.docs.amd.com/en/docs-7.14.1/about/release-notes.html): "hipFile is now included in the ROCm Core SDK... direct data transfers between storage and GPU memory ... part of AMD Infinity Storage"; [ROCm 7.14 blog](https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-7.14-blog/README.html). PyTorch's [HIP semantics doc](https://docs.pytorch.org/docs/stable/notes/hip.html) has a "hipFile (GPUDirect Storage)" section and explicitly says NVIDIA's GDS install/troubleshooting guide does not apply. |
| `hipFile` (AMD Infinity Storage) | **Exists, GA in 7.14**, currently hipFile 0.3.0 in 7.14.1; 0.4.0 in 10.0; 0.5.0 in 10.1; 0.6-0.7 on develop. Source in `ROCm/rocm-systems` `projects/hipfile`; delivered by TheRock. | C API: `hipFileHandleRegister()` with `hipFileDescr_t{hipFileHandleTypeOpaqueFD, fd}`, `hipFileBufRegister(devbuf, size, 0)`, `hipFileRead(fh, buffer_base, size, file_offset, buffer_offset)`, `hipFileWrite(...)`, `hipFileBufDeregister()`, `hipFileHandleDeregister()`, `hipFileGetOpErrorString()`/`HIPFILE_ERRSTR`. Async: `hipFileReadAsync/WriteAsync(..., hipStream_t)`, `hipFileStreamRegister(stream, flags)` with `HIPFILE_STREAM_FIXED_BUF_OFFSET` / `_FIXED_FILE_OFFSET` / `_FIXED_FILE_SIZE` / `_PAGE_ALIGNED_INPUTS`. Docs: [install](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/install/install.html), [registration](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/how-to/register-file-and-buffer.html), [sync API](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/reference/api-synchronous-io.html), [async API](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/reference/api-async.html). |
| hipFile fastpath requirements | Strict. `O_DIRECT`; device memory (`hipMemoryTypeDevice`); regular file or block device; ext4 `data=ordered` or XFS; offsets/sizes/buffer address aligned per `statx` (`stx_dio_offset_align`, `stx_dio_mem_align`); no NVMe multipath; max request 2^31 - page size; GPU must be a physical function (not SR-IOV VF). | [backends](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/reference/hipFile-io-backends.html), [troubleshooting](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/troubleshooting/troubleshooting.html), [known issues](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/troubleshooting/known-issues.html). Fastpath score 100 vs fallback score 1; only `ENODEV`/`EREMOTEIO` trigger automatic fallback retry. Env: `HIPFILE_ALLOW_COMPAT_MODE=false` (fail rather than fall back), `HIPFILE_FORCE_COMPAT_MODE=true`, `HIPFILE_UNSUPPORTED_FILE_SYSTEMS=true` (unsafe), `HIPFILE_STATS_LEVEL=1|2`. |
| Fastpath kernel/userspace stack | Needs Linux `CONFIG_PCI_P2PDMA=y`, ROCm >= 7.4 HIP exporting `hipAmdFileRead()` / `hipAmdFileWrite()`, and an amdgpu exposing `kfd_ais_rw_file` (verifiable in `/proc/kallsyms`). `ais-check` prints `Kernel P2PDMA support / HIP runtime / amdgpu / hipFile-capable volume`. Minimum I/O >=64 KiB to avoid pin/unpin lock contention. | [ais-check description](https://rocm.docs.amd.com/projects/hipFile/en/latest/how-to/checking-system-compatibility.html), [known issues](https://rocm.docs.amd.com/projects/hipFile/en/latest/troubleshooting/known-issues.html). Ubuntu 22.04's 5.15 kernel fails this check; HWE 6.8 fixes it. RHEL 9.8/10.2 had a backport that broke P2PDMA DMA mapping (memory corruption) - do not use fastpath there. |
| Async fastpath on 7.14 | **No.** 7.14's async API reference: "On the AMD backend, asynchronous operations are serviced through the fallback path rather than the fastpath." `hipFileReadAsync/WriteAsync` gained AIS fastpath only in **ROCm 10.1** (plus non-transparent failover). | [7.14 async API](https://rocm.docs.amd.com/projects/hipFile/en/docs-7.14.1/reference/api-async.html); [ROCm 10.1 release notes](https://rocm.docs.amd.com/en/docs-10.1.0/about/release-notes.html). Consequence: on 7.14, build overlap with 4-8 host threads calling **sync** `hipFileRead()`, or use `fio`'s hipFile engine for the microbenchmark. |
| `hipDMA` | No such public HIP API. Data movement is `hipMemcpy`/`hipMemcpyAsync` (SDMA/copy engine), `hipHostMalloc`/`hipHostRegister`, or hipFile for storage. HIP stream-memory ops `hipStreamWaitValue32/64`, `hipStreamWriteValue32/64` exist for GPU/CPU doorbells, not storage. | [HIP 5.1.3 programming manual](https://rocm.docs.amd.com/projects/HIP/en/docs-5.1.3/user_guide/programming_manual.html); [ROCm GPU memory concepts](https://rocm.docs.amd.com/en/docs-6.1.5/conceptual/gpu-memory.html). |
| rocSMI / AMD SMI GPUDirect flag | No "GPUDirect" toggle. rocSMI is being replaced by AMD SMI; neither exposes a GDS control. The actionable health check is `ais-check`, not a SMI flag. | [AMD SMI topics](https://rocm.docs.amd.com/projects/amdsmi/en/7.13.0-preview/doxygen/docBin/html/topics.html); [hwloc issue #710](https://github.com/open-mpi/hwloc/issues/710) (rocSMI deprecation). |
| TheRock | The new ROCm Core SDK build system (first production release 7.14). hipFile is built from TheRock/rocm-systems. gfx906 is **not** in the official 7.14 compatibility matrix (MI100 is the oldest Instinct listed); local gfx906 stacks are community/TheRock builds. TheRock issue #9149 asks for official MI50/MI60 support. | [compat matrix](https://rocm.docs.amd.com/en/docs-7.14.1/compatibility/compatibility-matrix.html), [TheRock transition guide](https://rocm.docs.amd.com/en/latest/about/transition-guide-TheRock.html), [issue #9149](https://github.com/ROCm/legacy-rocm-build/issues/5215). |
| HSA AMD GPU direct I/O | HSA has `hsa_amd_portable_export_dmabuf()` for **RDMA** (ROCmRDMA / amdkfd peer-memory client), not NVMe storage. No HSA "read NVMe" API. | [GPUDirect RDMA evolution](https://medium.com/@datenlord/the-evolution-and-implementation-of-gpudirect-rdma-19751f7b9413), [ROCmRDMA docs](https://cgmb-rocm-docs.readthedocs.io/en/latest/Remote_Device_Programming/Remote-Device-Programming.html). |
| NIXL / RIXL / MORI / AIC | NIXL now has `AIS` backend (`src/plugins/rocm_ais/`) and builds with `-Drocm_path`; ROCm issue #5837 says a RIXL hipFile plugin (the `cuda_gds` equivalent) was "coming soon" and the issue was closed. AMD's **ROCm AIC** KV tier (LMCache + NIXL + hipFile) supports MI300X/MI350 only - not gfx906. MORI is RDMA-oriented, not storage. | [NIXL repo](https://github.com/ai-dynamo/nixl), [issue #5837](https://github.com/ROCm/ROCm/issues/5837), [AMD AIC blog](https://rocm.blogs.amd.com/software-tools-optimization/amd-infinity-context/README.html). |
| CUDA/ROCm "unified" file-backed memory | NVIDIA supports direct GPU reads from `mmap()`'d files only on *full unified-memory* systems (HMM / Grace Hopper; CC >= 7.5), and file-backed pages do not migrate; no atomics on HMM. On AMD, GCN5 supports `hipMallocManaged()` but `new/malloc` is unsupported; without HMM/XNACK, managed memory is host-resident. Local MI50 reports `sramecc-:xnack-` (no retry faults). **So a file-mapped 10 GB "VRAM" via UM is not available here.** | [CUDA 13.5 UM guide, File-backed UM](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/unified-memory.html), [HIP 7.17 unified memory table](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/unified_memory.html), [OSTI HIP UM evaluation](https://www.osti.gov/servlets/purl/1883900). |

### What hipFile actually does

On a qualifying request the NVMe controller DMAs **directly into the `hipMalloc`'d VRAM buffer**
over PCIe; the CPU only submits/completes the request. It still *copies bytes into VRAM*, so the
consumer must reserve enough VRAM for the ring and the GPU must later use that buffer normally.
The fallback path is `pread()`/`pwrite()` + `hipMemcpy`, i.e. exactly the pinned-staging path,
with a host bounce buffer. `ais-stats` / `HIPFILE_STATS_LEVEL` tells you which path ran; `fio`
with AMD's `libhipfile` engine is the supported benchmark.

---

## 2. What works today, and the measured numbers that constrain us

### 2.1 Physics and local measurements

- PCIe 3.0 x16: 16 lanes x 984 MB/s after 128b/130b = ~15.75 GB/s raw; ~12 GB/s is the user's
  measured GPU link and a realistic H2D ceiling. MI50 is a PCIe 4.0 x16 part on paper, but this
  box negotiates 3.0. **One 12 GB/s link is shared with all other H2D/D2H traffic.**
- Local NVMe (Netac `1f40:5236`, PCIe4 controller at 0000:01:00.0): Strata's disk park measured
  **1.5-4.1 GB/s** once 0.1.48 reserved its budget up front; the broken 0.1.45 mode was
  **22 MB/s** page-cache reclaim. Individual checkpoint files of 566 MiB at 84 MB/s and 1.35 GiB
  at 22 MB/s are recorded in [fieldnotes 07](file:///root/gfx-build/portfolio/mi50-vllm-lab/refs/strata-gfx906-fieldnotes/docs/07-corrections.md) and
  [10](file:///root/gfx-build/portfolio/mi50-vllm-lab/refs/strata-gfx906-fieldnotes/docs/10-prefix-cache.md).
- For comparison, NVIDIA GDS publishes 7-14 GB/s on Gen4/Gen5 NVMe (not achievable here); hipFile's
  own doc says it should match `fio psync` on the same device/settings - **there is no published
  hipFile GB/s number for MI50/gfx906**, so the microbenchmark in §5 is mandatory.
- Local GPU BAR aperture is **not** the blocker: `lspci -vv` shows each MI50 with a 64-bit
  prefetchable Region 0 of **size=16G** at `0x384800000000` (card 0) / `0x384000000000` (card 1),
  plus a 2 MiB doorbell BAR. So the full VRAM can be exposed as a PCI memory window; only
  topology/IOMMU/driver support decides whether another device may DMA through it.

### 2.2 Strata's existing file/RAM tiers (source-verified, no engine change needed for A/B)

Source: local read-only checkout `/root/gfx-build/portfolio/mi50-strata`.

- `--mmap-experts`: experts are read in place from `experts.bin`/GGUF; OS page cache is the tier
  behind the VRAM cache (`src/program/generate.cpp:1285`, `docs/DETAILS.md:249`).
- `--resident-experts` / `--resident-cpu-experts` / `--resident-budget-gib N`: pinned or ranked
  RAM copy; docs warn `2x16 GB GPUs with 32 GB RAM` must use `--pcie-frac 0` (`DETAILS.md:251-271`).
- I/O prefetch (Linux): `STRATA_IO_PREFETCH=1`, `STRATA_IO_PREFETCH_DEPTH` (default **2**),
  `STRATA_IO_PF_THREADS` (default **8**), `STRATA_LOOKAHEAD_K` (default **10** experts/token),
  `STRATA_IO_PF_STAGE=1`, `STRATA_IO_PF_AHEAD=0`. It issues whole-blob `pread`s of the current
  layer's uncached experts and router-predicted next-layer experts into the page cache
  (`generate.cpp:7502-7547`, `:8933-9010`, `src/core/expert_source.cpp:1186-1220`).
- Decode gate / scheduler: `STRATA_IO_PF_GATE` (default on), `_LO`=0.55 / `_HI`=0.65 page-cache
  room, `_USEFUL`=0.10, plus `STRATA_IO_PF_SCHED=1` (deadlines + confidence admission),
  `_MINCONF`, `_BUDGET_MB` (default **256 MiB**), `_BUDGET_FRAC`, `_TARGET` (usefulness feedback
  scales the budget x0.7/x1.1), `STRATA_FILE_TIER_IDLE=0` to keep the policy fixed
  (`expert_source.cpp:1104-1130`, `:2038-2060`).
- Router lookahead: applies the *next* layer's router to the *current* layer's MoE input and warms
  predicted pages; `STRATA_LOOKAHEAD_STATS=1` scores it (`generate.cpp:8933-8975`).
- `--pcie-frac` controls the share of misses computed by GPU over PCIe rather than CPU; it changes
  last bits, so use the quality gate. `STRATA_EXCHANGE_ROTATE=1` and `STRATA_SH_STREAM=1` are
  byte-preserving host/stream arms that may shorten the exposed waits (local `host_ram_tuning.md`).
- Disk park: `include/strata/core/park_store.hpp` + `src/core/conversation_snapshot.cpp:259-312`
  parks conversation KV/state VRAM -> RAM -> NVMe via pinned staging. It is **not** a KV cache read
  path for decode and is not GPU-addressable.
- llama.cpp: `--mmap` maps GGUF pages (page-cache tier), `--n-cpu-moe N` keeps expert tensors in
  host RAM and streams selected rows H2D through pageable/pinned copies. Reports on PCIe 3.0 x16
  (RTX 2080 Ti) give whole-layer 58.5 vs expert-cache 53.0 tok/s, and with MTP 70.9 vs 46.1
  (secondary 2026 write-up); llama.cpp discussion #31450 shows 12.93 GiB transferred and
  "implied" 34-47 GB/s vs ~26-31 GB/s link rate - pageable H2D undercuts link rate
  ([discussion](https://github.com/ggml-org/llama.cpp/discussions/31450)). These are not MI50
  measurements; treat as order-of-magnitude only.

### 2.3 Interpreting the owner's baseline

Startup 95-175 s -> 61 s and ~40 GiB RAM freed is consistent with dropping the full pinned expert
arena to OS page cache. Decode 50 -> 11-37 tok/s and prefill 707 -> 481 tok/s is the cost of
serving expert blobs from the file tier without a hot RAM set.

Expert blob size measured locally: **IQ3_S 1.44 MiB/pair, Q4_0 2.64 MiB/pair** (fieldnotes 15 §5);
Flash Next has 48 layers, ~8-10 experts/token/layer. Worst-case all-miss traffic is therefore
48 x 10 x 1.44 MiB = **691 MiB/token**; at 50 tok/s that is **34 GB/s**, ~3x the whole PCIe 3.0
x16 link, so 50 tok/s cannot be recovered from NVMe alone. At the other end, a healthy VRAM cache
is 98.8-99.0% hit with only ~0.2 CPU expert entries per layer-window (~9.6 per window,
~14 MiB/window, ~0.4 GB/s at 50 tok/s). The measured 37 tok/s corresponds to a modest file share;
11 tok/s corresponds to near-all-miss streaming. **Conclusion: 10 GB of NVMe is useful as a
bounded prefetch/hot-tail tier, never as a 40 GiB arena replacement.**

Published Strata A/Bs that support the prefetch design (not measured on this box): 43 GB
IQ3_XXS pack on RTX 3060 12 GB with 32 GB cgroup RAM, cold cache, 5 interleaved pairs: decode
26.0/28.3/18.5 -> 35.2/34.4/24.7 tok/s (+38/+21/+33%) with io prefetch + gate; at 16 GB RAM only
+3-8% and cold 4K prefill 4-6% slower, so it stayed off ([release notes 0.2.1](file:///root/gfx-build/portfolio/mi50-strata/docs/release-notes-0.2.1.md)).
In the 24 GiB RAM-budget mode: 5.1-5.2 tok/s, 2.2 GB read per verify round (~3.5 tokens,
~3 GB/s), routing prefetch +14% ([UNSLOTH_Q4.md:298-305](file:///root/gfx-build/portfolio/mi50-strata/docs/UNSLOTH_Q4.md)).
`STRATA_IO_PF_STAGE=1` measured **-32.6%** on a 16 GB RTX 3060 and -19% on a Radeon 780M despite
+25.7% on a 32 GB 5070 Ti - do not assume staging helps gfx906; A/B it.

---

## 3. What must change to recover decode speed (design)

The critical constraint is: the exposed file traffic per *verify window* must stay below roughly
**96-160 MiB/window** (3-5 GB/s at a 32.8 ms window) and must be **ready before the layer needs
it**. Any design must also respect that gfx906 decode is latency-bound, not bandwidth-bound
(fieldnotes 15: 720 tiny kernels/token, CPU share ~67% exposed, ~32 us/kernel), so moving bytes
only helps if it removes the exposed CPU expert wait and the page-fault stalls.

### 3.1 Buffer sizes (concrete starting point)

- **VRAM ring for file-fed experts:** 8 slots x 64 MiB = **512 MiB** (pin only what is in flight;
  `hipMalloc` once, `hipFileBufRegister` once). 8 slots covers 3-5 windows of 96-160 MiB and absorbs
  NVMe latency jitter; 2x64 MiB is the absolute minimum ping-pong. If VRAM is tight, 4x64 = 256 MiB.
- **Host staging ring (only for fallback/io_uring arm):** 8 x 64 MiB page-aligned pinned buffers
  (`hipHostMalloc` or `mmap`+`mlock`+`hipHostRegister`); same slot count. Use `io_uring` /
  `O_DIRECT` with 1-4 MiB requests into these buffers, then `hipMemcpyAsync` to the VRAM ring.
  With hipFile fastpath there is **no host ring** - that is the point.
- **I/O chunk:** 4 MiB minimum for hipFile (well above the 64 KiB known-issue threshold), 8-64 MiB
  for linear scans; 1.44 MiB expert blobs are coalesced up to the chunk. All offsets/sizes 4 KiB
  aligned (`statx` may require more); max single request 2^31 - page size.
- **Budget:** `STRATA_IO_PF_BUDGET_MB=128` initially (256 MB is upstream default), grow to 256 only
  if usefulness stays >0.5 and decode improves. `STRATA_IO_PF_THREADS=8`.

### 3.2 Overlap schedule

Use a second host I/O thread pool (already 8 in Strata) and a second HIP stream `io_stream`;
all I/O is enqueued *before* the GPU reaches the layer that needs it.

```
window w starts (verify width ~1.66 tokens, T_window ~= 33 ms)
  t=0      GPU: layer l resident experts + CPU misses (own stream, as today)
           CPU: router lookahead for layer l predicts l+4 experts (K=10/token)
           I/O: issue hipFileRead / io_uring O_DIRECT for l+4 blobs into ring slot i+4
  t=2-4ms  completion -> (fallback only) hipMemcpyAsync(host slot -> VRAM slot, io_stream);
           record HIP event ev[i] on io_stream
  t=4-8ms  GPU kernel for layer l+2 issues hipStreamWaitEvent(ev[i]) on io_stream;
           stream waits only on the slot it actually needs, not on the whole batch
  t=~30ms  layer l+2 kernel completes; slot i released and reused for l+6
  repeat for all 48 layers; 4-layer depth gives ~4 x 0.7-1.4 ms of overlap per layer
```

Rules: (a) never block the main compute stream on an I/O completion that is not on its critical
path; (b) buffer at least two future layers ("double buffering" - depth >= 2, target 4);
(c) issue reads as whole blobs so the page cache/hipFile sees large sequential requests;
(d) retire slots by GPU event, not by CPU sleep; (e) gate the whole scheme on measured usefulness.

### 3.3 Knobs to change first (config/env only, one arm at a time)

1. `STRATA_IO_PREFETCH=1`, `STRATA_IO_PF_THREADS=8`, `STRATA_IO_PREFETCH_DEPTH=4`,
   `STRATA_LOOKAHEAD_K=10`, `STRATA_IO_PF_BUDGET_MB=128`, `STRATA_IO_PF_TARGET=0.5`,
   `STRATA_FILE_TIER_IDLE=0` so the policy cannot silently switch off.
2. `STRATA_IO_PF_SCHED=1` with per-read deadline ~0.7 x T_window; `STRATA_IO_PF_MINCONF=0.3` to
   admit only confident router predictions.
3. Keep a ranked RAM hot set with `--resident-budget-gib 24..32` (or `--resident-cpu-experts`)
   *instead of* relying on 40 GiB of page cache; the 10 GB NVMe file is the tail, not the arena.
4. `STRATA_EXCHANGE_ROTATE=1` (byte-preserving, removes a host memcpy in adaptive swaps) and
   `STRATA_SH_STREAM=1` (shared expert on a second stream; output documented identical, but gfx906
   untested and high variance). Then, only if the quality gate passes, a small `--pcie-frac` so the
   GPU computes some misses directly over PCIe.
5. Instrument: `STRATA_IO_STATS=1`, `STRATA_LOOKAHEAD_STATS=1`, `STRATA_DECODE_TIMING=1`, and read
   `expert tiers` / `routing prefetch` plus `/metrics` (`file_blobs`, `file_mb`, `ram_blobs`,
   `hit_rate`). Accept only if usefulness >0.1 (upstream's gate threshold), page-cache room stays
   >55%, and greedy hash / teacher-forced PPL is unchanged.

If none of those recovers >=90% of baseline, the remaining change is an engine patch: replace the
file tier's `pread`+`hipMemcpy` with registered `hipFileRead()` into the VRAM ring above. On ROCm
7.14 those reads must be synchronous (from I/O threads); do not design around
`hipFileReadAsync()` until ROCm 10.1.

---

## 4. Can userspace map an NVMe namespace's BAR into GPU VA and do P2P DMA?

**No, not on a stock kernel/stack. The exact blockers are:**

1. **Wrong memory.** An NVMe BAR0 is *control MMIO* (admin/queue doorbells and registers), not the
   namespace data. The SQ/CQs live in system RAM (or CMB), and the controller fetches commands and
   DMAs payloads to addresses supplied in PRPs/SGLs. Mapping BAR0 into GPU VA lets a shader ring a
   doorbell; it does **not** let a GPU load NVMe data with an ordinary memory instruction. To get
   data you must make the controller DMA into GPU memory.
2. **No userspace DMA mapping of VRAM into the NVMe's IOMMU domain.** Setting up an NVMe SQE with a
   pointer to VRAM requires an IOVA the IOMMU will translate to GPU pages. That mapping is a kernel
   operation: Linux PCI P2PDMA (`pci_p2pdma_add_resource()`, `pci_p2pmem_publish()`,
   `pci_p2pdma_map_sg()`/`dma_map_sg()`, `FOLL_PCI_P2PDMA`) or IOMMUFD (`IOMMU_IOAS_MAP_FILE` with
   a dma-buf/PAL). None of it is exposed as "map my VRAM for this nvme fd". See the
   [kernel p2pdma doc](https://docs.kernel.org/driver-api/pci/p2pdma.html): only devices that
   register a BAR as P2P memory can be providers, and in the NVMe driver that is essentially CMB.
3. **No dma-buf export of NVMe BAR0, and KFD rejects non-amdgpu dma-bufs.** `hsa_amd_interop_map_buffer()`
   internally calls `AMDKFD_IOC_GET_DMABUF_INFO`, which expects an amdgpu dmabuf; `hipMemImportFromShareableHandle()`
   likewise assumes another AMD GPU. The VFIO feature `VFIO_DEVICE_FEATURE_DMA_BUF` that can export
   BAR0 is not wired to the normal `nvme` binding.
4. **No upstream amdgpu PAL exporter.** The 2026 GPU-initiated-I/O PoC by Abdelhadi required a
   patched kernel implementing `amdgpu_dma_buf_map_phys()` / `amdgpu_vram_mgr_alloc_pal()`,
   `AMDGPU_GEM_CREATE_UNCACHED`, a patched HSA ioctl to return dummy dmabuf info, VFIO taking the
   NVMe away from `nvme` (so it is no longer a block device), manual `GCVM_INVALIDATE_ENG17_req`
   flushes to make CQ writes visible, and `glc/slc/dlc`/MTYPE=UC loads. It ran on an RDNA3 card
   (RX 7900 XTX), not gfx906, and the patches are not upstream
   ([blog](https://thegeeko.me/blog/nvme-amdgpu-p2pdma), [kernel tree](https://codeberg.org/a_hadi/linux_p2p_dma_amdgpu),
   [libnvm port](https://codeberg.org/a_hadi/nvme_gpu_p2p_amdgpu)).
5. **hipFile is the supported shortcut.** Its kernel hook `kfd_ais_rw_file` is exactly the
   orchestrator that performs the NVMe->VRAM P2P DMA for you - but it requires the matching kernel
   and ROCm stack, and it is **host-issued**, not GPU-initiated. There is no "GPU reads NVMe file"
   API in HIP/HSA in 7.14.

Local evidence that this box is not currently fastpath-capable: `/proc/kallsyms` has **no**
`kfd_ais_rw_file`, no `libhipfile.so`/`ais-check` under `/opt/rocm`, and no
`/sys/bus/pci/devices/*/p2pdma`. This is a host-kernel/amdgpu property; a container with ROCm 7.14
inside cannot supply it. (The 16 GiB BAR aperture is present, so BAR size is not the blocker.)

---

## 5. MINIMAL 10 GB EXPERIMENT (read-only research; plan only, not executed)

### Step 0 - preflight (no GPU job, no writes to the model)

```bash
# Which stack is actually building/running the engine?
readlink -f /opt/rocm; ls /opt/rocm/lib/libhipfile.so* /opt/rocm/bin/ais-check
dpkg -l | grep -Ei 'hipfile|amdrocm|rocm-(hip-runtime|core)|amdgpu-dkms'
uname -r; zcat /proc/config.gz 2>/dev/null | grep PCI_P2PDMA   # or /boot/config-$(uname -r)
grep -i kfd_ais_rw_file /proc/kallsyms
lspci -tv; lspci -vv | grep -A12 'Non-Volatile memory controller'
stat -f -c '%T %n' /the/nvme/mountpoint
```

Local result: `/opt/rocm -> /opt/rocm-7.2.0`, ROCm 7.2.0 packages, kernel `6.8.12-43-pve`,
no hipFile, no `kfd_ais_rw_file`. **If the engine really runs on 7.14 TheRock, confirm inside its
image/container and confirm the host kernel has the AIS hook; otherwise the fastpath is impossible
and the experiment should stop at the host-staged arm.** Do not install kernel/driver packages as
part of the minimal experiment.

### Step 1 - storage target (reversible)

Create a single **10 GiB** file `tier10.bin` on the ext4 (data=ordered) or XFS NVMe mount,
`fallocate` it, use 4 KiB-aligned offsets. Do not touch `/root/strata-ab/park` or production configs.
No new kernel module, no repartitioning needed.

### Step 2 - hipFile microbenchmark (~60 lines, pass/fail gate)

If `libhipfile.so`, `ais-check` (all four `True`) and `CONFIG_PCI_P2PDMA=y` are present:

```cpp
int fd = open("tier10.bin", O_RDONLY | O_DIRECT);
hipFileDescr_t d{hipFileHandleTypeOpaqueFD, fd};
hipFileHandleRegister(&fh, &d);
hipMalloc(&dev, 8ull<<27 /* 1 GiB */); hipFileBufRegister(dev, 1ull<<27, 0);
// 8 threads, 128 MiB slots, 4-8 MiB hipFileRead(fh, dev+slot*SZ, chunk, off, slot*SZ+in_chunk)
HIPFILE_ALLOW_COMPAT_MODE=false; HIPFILE_STATS_LEVEL=2;  // must fail, not silently fall back
```

Run the same binary twice: fastpath, and `HIPFILE_FORCE_COMPAT_MODE=true` (host-staged control).

**Pass:** >=6 GB/s sustained over 10 GiB with 4-8 MiB requests (i.e. >=50% of the measured 12 GB/s
link) AND `ais-stats` shows all requests on fastpath AND p99 small-request latency <2 ms AND no GPU
reset / `amdgpu` errors in `dmesg`. **Fail:** <3 GB/s, any fallback with compat disabled, alignment
errors, or instability. **Rollback:** kill the process; delete `tier10.bin`; no system/config change.
If Step 0 says the stack cannot do fastpath, run the control arm only (io_uring/O_DIRECT +
pinned `hipMemcpyAsync`) and record the ceiling; this still answers "what bandwidth can a tier have".

### Step 3 - engine A/B (config/env only, no source change)

Copy the production config to `/root/strata-ab/configs/tier10.json`; change only the expert-source
and I/O fields; never point at `/park`. Run A (current mmap baseline) -> B (tier arm) -> A' with the
same prompts, greedy, `max_tokens` 1024, `STRATA_DECODE_TIMING=1`, and one ~57k-token prompt.

- Arm B: `--mmap-experts` + `--resident-budget-gib 24` (hot RAM set), 10 GB NVMe tier file,
  `STRATA_IO_PREFETCH=1`, `STRATA_IO_PREFETCH_DEPTH=4`, `STRATA_IO_PF_THREADS=8`,
  `STRATA_LOOKAHEAD_K=10`, `STRATA_IO_PF_BUDGET_MB=128`, `STRATA_IO_PF_TARGET=0.5`,
  `STRATA_IO_PF_SCHED=1`, `STRATA_FILE_TIER_IDLE=0`.
- Optional follow-up single-variable arms: `STRATA_IO_PF_STAGE=1`, `STRATA_EXCHANGE_ROTATE=1`,
  `STRATA_SH_STREAM=1`, small `--pcie-frac` (quality gate required for the last one).

**Pass:** startup <=70 s, >=30 GiB RAM freed, short decode >=45 tok/s (90% of 50),
57k prefill >=650 tok/s (92% of 707), greedy hash or teacher-forced PPL within the existing gate,
`routing prefetch` usefulness >=0.1, and file traffic <=160 MiB/window at p99. **Fail:** decode
<40 tok/s, prefill <600 tok/s, usefulness <0.05, any output drift, or swap reappears.
**Rollback:** restore the original config file, restart the service; delete `tier10.json`.
Neither Step 2 nor Step 3 changes source or kernel state.

### Step 4 - only if Step 2 passed and Step 3 failed: engine integration (separate project)

Implement a hipFile expert source: register the 10 GB file and 512 MiB VRAM ring once; I/O threads
call sync `hipFileRead()` for router-predicted blobs; `hipStreamWaitEvent` gates the compute stream;
keep the existing quality gate. Expected gain is bounded by (a) the link rate, (b) the miss rate,
and (c) how well the 10 GB hot tail overlaps with routing; do not promise full arena recovery.
KV tier via LMCache/NIXL/AIS is **not** a gfx906 path today; Strata's `park_store.hpp` only
saves/resumes parked conversations at 1.5-4.1 GB/s, and 10 GB at 24.75 KB/token (local park
number) is ~400k tokens of KV.

---

## 6. Confidence and open questions

**High confidence:** hipFile exists and is GA in ROCm 7.14 with the exact C APIs and fastpath
requirements above; 7.14 async uses fallback; P2PDMA/HWE kernel requirement; no public userspace
NVMe BAR->GPU mapping or file-backed GPU VM on gfx906; local stack is 7.2 without AIS symbols;
MI50 VRAM BAR is 16 GiB; the 40 GiB-arena-to-NVMe trade cannot be bandwidth-neutral.

**Medium confidence:** that a TheRock 7.14 gfx906 build includes a working hipFile fastpath
(hipFile is arch-independent in docs, but gfx906 is outside the official compatibility matrix);
that 10 GB of hot-tail NVMe plus deeper router prefetch recovers >=90% of decode on this box; the
quoted third-party tok/s and GB/s numbers (different GPUs, not MI50).

**Unknown until measured:** hipFile fastpath GB/s and latency on this exact PCIe 3.0 x16 box;
whether gfx906's community amdgpu exposes `kfd_ais_rw_file`; whether `STRATA_IO_PF_STAGE` helps or
hurts here; quality impact of any `--pcie-frac` change.

**Key references (in addition to inline links):** local
`/root/gfx-build/portfolio/mi50-vllm-lab/refs/strata-gfx906-fieldnotes/docs/{01-hardware-and-baseline,07-corrections,10-prefix-cache,15-why-decode-stops,16-production-config-0.1.59}.md`;
`research_notes/MI50 Flash Next speed/{host_ram_tuning,flashnext_hotspots,other_engines,from_scratch_stacks}.md`;
`/root/gfx-build/portfolio/mi50-strata/docs/{DETAILS,AMD_HIP,UNSLOTH_Q4,release-notes-0.2.1}.md` and
`src/program/generate.cpp`, `src/core/expert_source.cpp`, `include/strata/core/park_store.hpp`.
Open ROCm issue [#5837](https://github.com/ROCm/ROCm/issues/5837) and
[TheRock #9149](https://github.com/ROCm/legacy-rocm-build/issues/5215) track gfx906/GDS gaps.
