# Sink-protected asymmetric KV quantization for Qwen3.8-Flash-Next at 120k (gfx906)

Status, 2026-12-01: **wired, opt-in, not built or measured**. One new, opt-in header plus three
allowed integration edits:

```
engine/src/kernels/cuda/kv_sink_precision_gfx906.hip.h   (new header, owned)
include/strata/kernels/kv_stream.hpp                     (format value, overlay pointers, registry)
src/core/layer.cpp                                       (switch, sizing, init, append, gather, rebuild)
src/kernels/cuda/qsa_prompt_attn.cu                      (prompt fallback for the mixed cache)
```

No build, GPU run or commit. `--kv` defaults and every path with the switch off are unchanged.
Section 8 records the actual wiring and its limits; sections 1-7 are the original contract.

## 1. What it does

| Region of logical cells | Storage | Why |
|---|---|---|
| `0 .. sink_n-1` (default 8) | raw FP16 bits, `sink_k` / `sink_v` | attention sinks: a few tokens the softmax keeps returning to; rounding them costs quality out of proportion to their size |
| `n_kv-recent_n .. n_kv-1` (default 4096) | raw FP16 bits in a **ring** `[cell % recent_n]`, `ring_k` / `ring_v` | newest tokens, including the ~2051-cell selection tail (`qsa_selection_width`, `include/strata/kernels/qsa.hpp:133`) |
| everything between, "middle" | **K** as Q8_0 (int8 codes + fp16 scale per 32), **V** as Q4_0 (4-bit codes + fp16 scale per 32) | K drives the scores and needs the extra bits; V is averaged over many cells |

A middle cell is written **once**, at the moment it slides out of the recent window. The step append
reads that cell out of the ring slot that the *new* cell is about to overwrite, quantizes it, barriers,
then writes the new fp16 cell into the same slot (`kv_sink_precision_gfx906.hip.h:229-273`).

Codecs are the engine's existing ggml codecs, not new math:

* Q8_0: `d = fp16(max|x| / 127)`, `q = clamp(rint(x / fp16(d)), -127, 127)`, value `q * fp16(d)`
  (same contract as `include/strata/kernels/kv_q8.hpp:5-8`; group changed 64 -> 32 to be ggml Q8_0).
* Q4_0: `d = fp16(mval / -8)` where `mval` is the value of largest `|x|`,
  `q = clamp(trunc(x/d + 8.5), 0, 15)`, value `(q-8) * fp16(d)`, with the all-lanes tie rule from
  `src/kernels/cuda/kv_q4.cu:75-91`.
* fp16 conversion uses `f16_from_f32` / `f32_from_f16` from `include/strata/kernels/f16_bits.hpp:37,73`
  (round-to-nearest-even, oracle-checked; `__float2half` is deliberately not used).

## 2. Concrete layouts (real artifact: `head_dim=256`, `n_head_kv=2`, `page_size=4`)

Device pools (`KvsPools`, header `:111-120`):

```
sink_k / sink_v : uint16_t [sink_n][n_head_kv][head_dim]              // 8 * 2 * 256 * 2B = 8 KiB
ring_k / ring_v : uint16_t [recent_n][n_head_kv][head_dim]            // 4096 * 2 * 256 * 2B = 4 MiB
k_q8            : int8_t   [page][n_head_kv][page_size][head_dim]     // 256 B/row
k_scale         : uint16_t [page][n_head_kv][page_size][head_dim/32]  // 16 B/row
v_q4            : kvs_block_q4_0 [page][n_head_kv][page_size][head_dim/32] // 8*18 = 144 B/row
```

`kvs_block_q4_0` is `{ uint16_t d; uint8_t qs[16]; }`, 18 bytes (`header:59-65`). The `page` index is
the **existing** physical slot from `page_table[cell / page_size]` (`header:180-186`); the host mirror
uses the identity layout `((cell/page_size)*n_head_kv + h)*page_size + cell%page_size` (`header:188-190`).
Rows are laid out exactly like `QsaAttnPools` / `KvHostPools` (`include/strata/kernels/qsa_decode_attn.hpp:23-33`,
`include/strata/kernels/kv_stream.hpp:32-42`), so no reader outside the gather changes.

Static arithmetic, **not measured**: per middle cell 2 heads x (272 B K + 144 B V) = 832 B, versus
2048 B/cell in FP16. At 120k with 4104 fp16 cells: ~92 MiB/layer middle + ~8 MiB/layer fp16,
about 1.19 GiB over 12 QSA layers versus ~2.75 GiB for the all-FP16 pool (~57 % less VRAM for the
authoritative KV; the host mirror has the same shape). These numbers must be re-derived from the
engine's own allocation log before they are quoted anywhere.

## 3. Exact API (all in `namespace strata::kernels::kvs906`)

Sizing / validation, host-side, always compiled:

| Symbol | Header line | Contract |
|---|---|---|
| `KVS_Q8_GROUP`, `KVS_Q4_GROUP`, `KVS_SINK_MAX`, `KVS_DEFAULT_SINK`, `KVS_DEFAULT_RECENT` | 52-57 | 32, 32, 8, 8, 4096 |
| `struct kvs_block_q4_0` | 60 | 18 bytes, `static_assert` at 65 |
| `struct KvSinkLayout {sink_n, recent_n, head_dim, n_head_kv, page_size}` | 68 | passed **by value** to every kernel: constant across tokens, graph-safe |
| `kvs_make_layout(const QsaShapes&, int sink_n, int recent_n)` | 77 | derive from engine geometry |
| `kvs_layout_valid(const KvSinkLayout&)` | 84 | sink 1..8, recent >= 32 and multiple of page_size, head_dim % 32 == 0 |
| `kvs_fp16_row_bytes`, `kvs_q8_row_bytes`, `kvs_q4_row_bytes` | 91-97 | per head row |
| `kvs_sink_bytes`, `kvs_ring_bytes`, `kvs_middle_bytes(L, n_pages)` | 100,103,106 | allocation sizes; `n_pages` = middle pages only |
| `struct KvsPools` | 112 | 7 device pointers; on a host mirror, null means "no host copy" |
| `kvs_gather_scratch_bytes(L, max_ids)` | 123 | two uint16 planes |

Device codec primitives (under `detail`, `__HIPCC__` only):

| Symbol | Line | Notes |
|---|---|---|
| `q8_group(float x, int8_t& q) -> uint16_t d` | 132 | 32 lanes, width-32 shuffle reduction |
| `q4_group(float x, uint8_t& byte) -> uint16_t d` | 148 | packed nibbles; lanes 0..15 write |
| `q4_value(const kvs_block_q4_0*, int t) -> float` | 166 | dequant |
| `region_of(cell, n_kv, L)` | 174 | 0 sink / 1 recent / 2 middle |
| `middle_row`, `host_middle_row` | 181,189 | paged VRAM vs identity host address |
| `store_middle_k`, `store_middle_v`, `store_f16_cell` | 193,201,212 | single definition of each store |

Launch APIs (host call sites, `__HIPCC__` only):

```cpp
// header:367 - graph-safe; pos from device step[kStepPos]; kcur/vcur are float [n_head_kv,head_dim]
void kvs_append_step(const KvsPools& dev, const KvsPools& host_copy,
                     const int32_t* page_table, const int32_t* step,
                     const float* kcur, const float* vcur, const KvSinkLayout& L, void* stream);

// header:377 - prompt path; pos0 host scalar, NOT capturable; no concurrent kvs_gather_step
void kvs_append_batch(const KvsPools& dev, const KvsPools& host_copy,
                      const int32_t* page_table, int64_t pos0, int64_t T,
                      const float* K, const float* V, const KvSinkLayout& L, void* stream);

// header:387 - drop-in for kv_gather_q4_step / kv_gather_q8_step; n_ids from step[kStepWidth]
void kvs_gather_step(const KvsPools& pools, const int32_t* page_table, const int32_t* ids,
                     const int32_t* step, int64_t max_ids, const KvSinkLayout& L,
                     uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

// header:399 - parked-resume rehydrate of the two small fp16 regions; not capturable
void kvs_rehydrate_f16(const KvsPools& dev, const KvsPools& host_copy,
                       const KvSinkLayout& L, void* stream);
```

`step` is the existing `(kStepCount,) int32` device buffer (`include/strata/kernels/qsa.hpp:156-168`).
`ids` is the existing selection array, `max_ids` its capacity. `k_scratch`/`v_scratch` are the same
FP16 scratch `[id][kv_head][head_dim]` that `kv_gather_q4_step` (`kv_q4.hpp:61`) and
`kv_gather_q8_step` (`kv_q8.hpp:42`) write.

## 4. Integration with QSA / KV buffers (conceptual only — no edits made)

1. **Geometry.** `kvs_make_layout(qsa_shapes(g), 8, 4096)` (`include/strata/core/layout.hpp:29`, used in
   `src/core/layer.cpp:789,809`); replace
   `kv_pool_bytes` (`src/core/layer.cpp:757-766`) with `kvs_sink_bytes + kvs_ring_bytes +
   kvs_middle_bytes(pages)`; the sink and ring are always resident, so only middle pages participate
   in `kv_plan`/`--kv-resident` and the residency map (`kv_stream.hpp:65-80`).
2. **Pools.** `QsaState` gains the seven pointers; `qsa_attn_pools(st)` (`include/strata/core/layer.hpp:329`)
   returns them through the extended `QsaAttnPools`. The ring/sink are excluded from the page table.
3. **Append.** In `layer.cpp`'s step-append branch (around `:1222-1241`, where K8V4 chooses between
   `kv_append_q8_step` and `kv_append_q4_step`), call `kvs_append_step` instead. The prompt path uses
   `kvs_append_batch` with the FINAL `pos0+T` classification; the caller must not gather until the
   batch completes. If K/V are rotated (the `--kv q4_0` FWHT, `kv_q4.hpp:40-42`), feed already-rotated
   K/V and keep applying the matching inverse to the attention output — this header does no rotation.
4. **Read.** Swap the gather call for `kvs_gather_step`; `qsa_attend`, `qsa_decode_attn_*`, the native
   attention adapter and the indexer are untouched. The selection still runs on the FP32 indexer keys.
5. **Format dispatch.** Add a fifth `KvFormat` value (`kKvSink = 4`) beside `kKvF16/kKvInt8/kKvQ4/kKvHybrid`
   (`include/strata/kernels/kv_stream.hpp:44-48`), plus branches in `kv_block_bytes`, `kv_stream_resolve`
   (`:88`), `kv_stage_from_host`/`kv_unstage_to_host` (`:102,108`), and the prompt-attention format
   switch in `qsa_prompt_attn.cu`. These are edits to existing files and are **not** in this deliverable.
6. **Switch.** Follow the project rule: opt-in env/flag, default path byte-identical (e.g.
   `STRATA_KV_SINK_PRECISION=1`, analogous to `STRATA_TOPK906=1` in
   `src/kernels/cuda/qsa_topk906_gfx906.hip.h:3`); never change `--kv` defaults.

## 5. Parking and prefix cache — what must stay intact

* The host mirror is authoritative, as in `kv_stream.hpp:11-19`: the step and batch append write it
  always, and the VRAM middle page only when `page_table[page] >= 0`. Nothing goes stale on a rejected
  draft or a resumed conversation.
* `ConversationKv` (`include/strata/core/conversation_cache.hpp`) gains buffers for sink, ring and the
  three middle arrays; all seven pointers must be added to **both** `conversation_park_buffers` overloads
  (`conversation_cache.hpp:208-217`) so `park_settle`, `park_pageout`, `park_prefetch` and
  `conversation_park_file_bytes` (`:235-251`) keep covering every K/V byte. `park_store.hpp` itself
  does not change; the buffers remain file-backed `ConversationBuffer`s (`conversation_buffer.hpp:157`).
* A parked resume restores with `kvs_rehydrate_f16` (small fp16 regions) plus the normal streaming
  resolve for middle pages. The conversation identity key is the token-id sequence
  (`conversation_covers`, `conversation_cache.hpp:258`): the region of a cell is a pure function of
  `(cell, n_kv, sink_n, recent_n)`, so a restored prefix classifies identically and its bytes match
  the snapshot bit for bit. No prompt-cache hash or `--conversation-cache-*` default changes.
* The `--kv-resident` window semantics stay: VRAM holds only the middle pages named by selections;
  the ~8 MiB/layer fp16 regions are the fixed cost of sink protection.

## 6. 120k PPL gate requirements — to RUN, not yet run

The project's release gate (`lab/STRATA-GFX906-PLAN.md:29`, `lab/STRATA-LAB.md:106`) is:

1. **Quality:** `python3 lab/strata/ppl.py --build /scratch/build/<id> --config
   /strata/lab-configs/flashnext-lab.json --label <name>` under
   `lab/gpurun -p strata -g 0,1 -t 1200` (`SESSION-HANDOFF-2026-11-27.md:102-104`). The harness pins
   `eval.txt` (sha256 `5707ac033fbdfb5ff507236ac8df681e1293c64065c94c788d2be27d1c3eeb02`,
   7727 tokens / 7726 positions), and applies `--adapt-every 0 --prompt-cache 0
   --conversation-cache-mib 0 --conversation-cache-slots 0 --short-read <tokens+64>`
   (`lab/strata/ppl.py:9-18,88-99`).
   Pass condition (`SESSION-HANDOFF-2026-11-27.md:209`; `RESULTS.md:114,124-125`):
   `bad == 0`, `target_match == 1.0`, and
   `|ppl - 10.4986| / 10.4986 <= 0.003`. The gate is `max(3 x 0.066 % run-to-run spread, 0.3 %)
   = 0.3 %`, i.e. about +/-0.0315 PPL around 10.4986. Compare like-for-like config/model/pack:
   some local config snapshots give a different reference (e.g. 10.174649 in
   `strata-scratch/ppl/gdn-ppl-base-20261201-142944/results.json`), so **always run a same-day base
   arm** and use that spread, not a stale absolute.
2. **Speed:** three short prompts plus the 61k/120k decode table (`STRATA-GFX906-PLAN.md:29`), with
   `bench.py --turns --long-tokens 120000` (`HANDOFF-FN-HY4.md:106`, `RESULTS-fn-next.md:92-93`);
   report prefill and decode tok/s, ms/window, MTP acceptance, KV MiB and per-card sclk/temperature.
3. **Resumed-prefix correctness at 120k:** the agent-turn pattern (request 1 = 120k prompt,
   request 2 = same conversation + ~2k tokens, request 3 = idle repeat) with parking on
   (`STRATA-LAB.md:186`) and a parked/unparked byte check of the seven K/V buffers.
4. **Baseline for this scheme:** local MI50 Flash Next best is ~660 tok/s prefill and ~46-48 tok/s
   decode at 120k (`RESULTS-fn-next.md:92-93`). These are cited from existing lab documents;
   **this work produced no measurement**. Quantization is lossy, so a PPL pass is not guaranteed:
   if the 0.3 % gate fails, enlarge `recent_n`/`sink_n` or promote V to Q8_0 before considering any
   deployment; do not loosen the gate.

## 7. Compile risks (static analysis only — no compile attempted)

1. **Include path:** the header includes `strata/kernels/f16_bits.hpp` and `strata/kernels/qsa.hpp`.
   The engine build has `<repo>/include` on the path; a standalone `hipcc` scratch compile must add
   `-I<repo>/include`, or the two small headers must be vendored locally. Unverified.
2. **`__HIPCC__` guard:** device code and launchers are only compiled by hipcc; a plain host TU sees
   the layout structs only. Intentional, but a caller that includes the header in a `.cpp` and calls a
   launcher will fail at link time.
3. **Shuffles on gfx906:** width-32 `__shfl_xor_sync`/`__shfl_down_sync` in a 32-lane block mirrors
   `kv_q4.cu:75-91` and `kv_q8.cu:48-54`, which build on this branch. The `uint8_t` argument to
   `__shfl_down_sync` is also copied from proven code; if a ROCm revision rejects it, cast to `unsigned`.
   Wave64 packs two such blocks per wave; verify parity, not just compilation.
4. **32-lane blocks:** one codec group per workgroup wastes half a wave on MI50. It was chosen for
   bit-level parity with `kv_q4.cu`, not speed. A 64-lane/two-group variant is a later A/B.
5. **Kernel args:** `KvSinkLayout` and `KvsPools` are trivially copyable structs passed by value. HIP's
   kernel ABI should handle them; confirm no unexpected padding in the compiled signature.
6. **`dim3` sizes:** batch grid.x is `T` (<=120000 on 32-bit grid x, legal), grid.z = `head_dim/32` = 8.
7. **No `-ffast-math`:** the codecs and fp16 converter rely on IEEE rounding; `-O3 --offload-arch=gfx906`
   only. `HSA_XNACK=0`, no `HSA_OVERRIDE_GFX_VERSION` (mi50-vllm-lab/AGENTS.md).
8. **`hipMemcpyAsync` in `kvs_rehydrate_f16`:** valid only for pinned/UVA host mirrors. If the mirror
   is pageable memory, fall back to synchronous `hipMemcpy`.
9. **Not wired:** no `KvFormat` value, no `layer.cpp` hooks, no parity test, no CMake entry. Until
   items 3/4 of section 4 are done in existing files, this header cannot be exercised by the engine.
10. **Parity test needed first:** mirror `src/kernels/kv_q4_parity.cpp` / `kv_q8_parity.cpp` with a
    CPU reference over sink/ring/middle classification, a permuted page table, a non-resident page,
    and a parked-resume round trip. All gate claims stay "not run" until that passes.

## 8. Wiring that was actually added (no build / GPU / commit)

* Switch: `STRATA_KV_SINK_PRECISION=1`, compiled only under `STRATA_HIP_GFX906`
  (`src/core/layer.cpp:51-80`). Off => zero new calls, zero new allocation, existing K8V4/FP16 paths
  execute the same instructions as before.
* The state masquerades as `kKvHybrid` (`include/strata/core/layer.hpp:322-325` reads `st.kv_hybrid`),
  so `kv_stream.cu`, `kv_block_bytes`, prefill staging and conversation snapshots keep their exact
  K8V4 middle layout: int8 K with one fp16 scale per 64, rotated Q4_0 V (18 B / 32 values).
  The engine-facing kernels in the new header write those runs with the same codecs as the header's
  standalone Q8_0/Q4_0 primitives; the only new bytes are the fp16 overlay.
* Overlay pointers live in `KvHostPools` (`kv_stream.hpp`), pinned device-mapped, so no `QsaState`
  layout change and no new snapshot format was needed. Carved from the same pinned host allocation
  (`src/core/layer.cpp:1027-1073`); requires `--kv-resident` (checked at `:917`).
* Sizing `src/core/layer.cpp:879-889`; zero `:1126-1135`; decode append `:1366-1373` (V gets the
  hybrid Hadamard rotation, K/q stay raw); decode gather `:1433-1443`; rebuild on prompt/resume
  `:1159-1167`. The rebuild is triggered once on init/zero and on an `n_kv` jump or rewind
  (`kv_sink_overlay_stale`, `src/core/layer.cpp:108`), not on ordinary decode steps.
* Prompt path: `qsa_prompt_attn.cu` gathers the mixed cache into FP16 scratch and reuses
  `qsa_attend_step` (`:2474-2530` region), rebuilding the overlay for each prompt chunk first.
  It is the correctness path, not the K1 tensor path, and is opt-in only.
* **Known limit:** the overlay is rebuilt from the snapshotted quantized middle runs, so a parked
  resume restores the sink/recent cells through Q8_0/Q4_0 rather than bit-exact FP16. Parking stays
  functional (no missing KV), but this delta must be measured before deploy. The PPL gate uses
  `--conversation-cache-* 0`, so it does not exercise this path.

Compile risks 1-10 above still apply; in particular the new header is HIP-only and needs the
engine's `-Iinclude` and gfx906 include path. No compile was attempted.
