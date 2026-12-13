# Trained loop adapter — wiring state and remaining hooks (2026-12-01)

Status: **opt-in, default-off, not quality-gated**. No deploy, no service restart, no commits.
Branch `gfx906-fn-1127`; host changes are uncommitted.

## Done in this session (CPU/code only)

1. `include/strata/core/loop_adapter.hpp` + `src/core/loop_adapter.cpp`
   - Added `fn_loop_adapter()` / `set_fn_loop_adapter()` — process-wide accessor.
     Null on the default path; every hook MUST be gated on it being non-null.
2. `src/program/generate.cpp`
   - `Options::loop_adapter`; parser `--loop-adapter DIR`; env equivalent `STRATA_FN_LOOP_ADAPTER`.
   - One-time load + `upload()` before session allocation/graph capture (inserted just before
     the `// ---- CUDA0's session` block, ~line 6700). A single `cudaMalloc` + one H2D copy of the
     268 MB blob; `static` owner objects declared so the ops outlives the adapter destructor.
   - `usage()` help line.
   - With neither flag nor env the block is skipped: default path byte count unchanged.
3. `strata-scratch/tools/loop_adapter_parity.hip.cpp` (+ `...parity.sh`)
   - Standalone gfx906 parity of all five device primitives against a **double** CPU reference,
     using the real checkpoint tensors and `device_as<float>()` offsets:
     entry norms, workspace entry, mixer norm + cross-pass mixer, rank-16 LoRA, LoopCD.
   - Also checks bypass/inactive paths are bit-exact.
   - Builds clean: `bash tools/loop_adapter_parity.sh build` (compile rc=0).
   - **Not yet RUN on GPU** — the GDN-window-state proof held the single GPU slot.

Verification so far: host loader test `PASS all loop_adapter checks`; parity binary compiles
for gfx906 with no errors. No engine build yet (needs `strata_build` slot + MemAvailable ≥18 GB).

### Bugs found and fixed in the prepared device header (this session)
First GPU parity run (2026-12-01 22:59 UTC) failed 4 of 11 checks; all were header bugs, not
tolerance issues:

1. **`lad_lowrank_project()` lane bug:** every lane loaded the SAME 16-B vector (`u + k`), so the
   wave64 reduction produced 64× a 1/64 partial sum. Fixed: each lane now reads `u + k + lane*V`
   and the scalar tail is distributed across lanes. Affected workspace entry, mixer and LoRA.
2. **`lad_grouped_rms_kernel()`/entry stride bug:** `launch_entry_norms()` launched `n_tokens*hc_count`
   rows for both halves of the concat but offset `y` by only `hc_hidden`, so with `n_tokens>1` the
   anchor half overwrote the previous token's prev half. Fixed: the kernel takes an explicit
   `y_token_stride` (`kCatElems` from the entry helper, default `hc*hidden` for the mixer).
3. **`rem_delta` ignored:** `lad_lowrank_project()` applied `pass_delta` for both the pass and
   remainder gate, so `launch_lora_rank16()` silently ignored its `rem_delta` argument. Fixed:
   separate `rank_gate`/`rem_gate` pointers; `lora_rank16_kernel` passes `pass_delta`/`rem_delta`.

The parity test's CPU reference was updated to check the corrected `rem_delta` math. Identity paths
(bypass/inactive) passed bit-exact in the failing run, and `rms`, `mixer_norm`, `loopcd` passed.

### Parity result (2026-12-01 23:08 UTC): PASS, 0 failures / 11 checks
After the three header fixes, `loop_adapter_parity.sh run` passed every check against the double
CPU reference. Worst relative RMS was `5.9e-08`; the identity paths are bit-exact. Log:
`/tmp/opencode/loop_parity_final.log`. This closes plan step 4.1.1 (kernel parity).

### First T=1 identity gate (2026-12-01 23:45 UTC): FAILED, root cause found and fixed
`loop_adapter_gate.sh` first run: base PPL 10.227824, T=1 10.379641 (Δ+1.48%). The adapter was
uploaded at startup even with `STRATA_FN_LOOP_LANES=0`; that 268 MB allocation happens BEFORE the
engine sizes its expert VRAM cache, shrinking it from 4828 to 4722 slots (confirmed in both engine
logs) and changing outputs. Fix: `generate.cpp` now loads the blob to host but only calls `upload()`
when `STRATA_FN_LOOP_LANES > 0`; all wrappers also check `on_device()`. The gate script now supports
`ppl` / `bench` modes so each fits the 1200 s `strata` profile (the combined run was killed at 1200 s).

### PPL gate 2026-12-02: box nondeterminism established; strict identity not measurable
After the host-only fix, engine expert-cache sizing is identical for base and T=1 (4828/5364 slots).
PPL results: base 10.227824, T=1 10.174649, T=2 10.351057. A control run with ONLY
`STRATA_FN_LOOP_LANES=0` (no adapter at all) gave 10.164569 — a ~0.5% spread with no adapter loaded.
The TSV NLLs differ at ~7720/7726 positions but token IDs are identical, consistent with the known
CPU-vs-GPU expert Execution mix nondeterminism on this box (handoff: no greedy-SHA gate). Therefore
the `1e-6` PPL identity check in `loop_adapter_gate.sh` is not a valid gate here; the real guarantee is
structural: with no adapter env there is no load, no device allocation and no new kernel launch.
T=2's +1.7% PPL vs the no-LoRA spread is a real quality change (expected for the trained adapter) and
does NOT pass the 0.3% lossless gate — keep the adapter off by default.

### Wiring added after that (still unbuilt at the time of this note)
- New host wrapper TU `src/kernels/cuda/loop_adapter.cu` + header `include/strata/kernels/loop_adapter.hpp`
  (added to `strata_kernels` in CMakeLists). Every wrapper is a no-op when no adapter is loaded or pass==0.
  Compiles for gfx906 (`hipcc -c` rc=0).
- `src/core/layer.cpp`: 8 opt-in LoRA hooks (GDN qkv/z/out, MoE router, QSA k/v/q/o).
  Shared-expert LoRA is NOT hooked: `shared_expert()` computes gate/up/down internally with no exposed
  intermediate output. The adapter has those tensors, so this is a known gap.
- `src/core/verify.cpp`: 2-pass driver sets pass globals after capture, calls workspace entry before
  pass 1 and cross-pass mixer per core step; LoopCD extrapolation is skipped when the adapter is loaded
  (checkpoint `loop_cd_omega = 0.0`; the untrained path keeps its 0.15).
  Caveat: the mixer's `m_prev` is approximated by the current residual R_ — per-step previous-pass
  snapshots are not carved. This is a known quality risk to be judged by the T=2 PPL gate.
- `tools/loop_adapter_gate.sh`: T=1 byte-identity PPL gate + T=2 quality/token-count bench harness.
  No deploy is performed by that script.

## Required order (from the newest performance plan, §4.1)

1. **Run the parity test** (`tools/loop_adapter_parity.sh run`) and fix any numeric mismatch.
2. Wire loader + device math (loader/CLI part done; math hooks below).
3. Prove T=1 byte-identical (adapter loaded, pass count 1 ⇒ zero new launches).
4. Prove cache snapshot/restore + speculative rollback.
5. PPL + task-level gates; 6. tokens/task and wall-clock/task.

## Remaining hooks — exact call sites (explore map, 2026-12-01)

All are host `.cpp`; device math lives in `engine/src/kernels/cuda/loop_adapter_gfx906.hip.h`
(launch helpers at lines 431/447/459/477/497/512) and is reachable from a host TU only through a
host wrapper declared in `include/strata/kernels/*.hpp` and defined in a `.cu` in `strata_kernels`
(the `STRATA_GDN_WINDOW_STATE` pattern: `fused_gdn.hpp:51-67` → `fused_gdn.cu:191-236`).

### A. Rank-16 LoRA on wrapped projections
Call `launch_lora_rank16<T>(x, lora_a, lora_b, pass_delta, rem_delta, base_y=projection output,
out=projection output, n_tokens, in_dim, out_dim, n_slots=7 core / 0 coda, max_slot=6,
p_idx=T-2, rem_idx=1, has_pass_gates=core, active=true, scale=2.0f, stream)` immediately after
each projection GEMV (out may alias base_y; each CTA reads its own output element before writing):

- GDN qkv: `src/core/layer.cpp:364` (`gemv_quantized(..., b.qkv, ...)`)
- GDN gate/z: `src/core/layer.cpp:450` (`b.z`)
- GDN ssm_out: `src/core/layer.cpp:471` (`out`)
- MoE router: `src/core/layer.cpp:505` (`b.logits`), window variant `:552`
- Shared expert: `src/core/layer.cpp:592`
- QSA projections: `src/core/layer.cpp:1297+` (indexer/K/V/Q GEMVs), output projection `:1486`

Module lookup: `LoopAdapter::core_modules(step)` / `lora(step, suffix)` and `coda_module(layer, suffix)`
(`loop_adapter.hpp:250-257`, impl `loop_adapter.cpp:882-902`). Map engine layer → core step using
`config.core_start/core_end`; coda covers the first `config.coda_lora_layers` coda layers.

**Mapping resolved from the real checkpoint's tensor names/shapes (2026-12-01):** core steps 0..15
and coda layers 0..7 use a 3-GDN + 1-QSA pattern (step % 4 == 3 is `self_attn`, otherwise `linear_attn`).
Projection suffix ↔ engine weight (shapes agree exactly):

| adapter suffix | engine projection | lora_a → lora_b |
|---|---|---|
| `layer.linear_attn.in_proj_qkv` | GDN `attn_qkv.weight` → `b.qkv` (`layer.cpp:364`) | 2560 → 10240 |
| `layer.linear_attn.in_proj_z` | GDN `attn_gate.weight` → `b.z` (`:450`) | 2560 → 6144 |
| `layer.linear_attn.in_proj_a/b` | GDN `ssm_alpha/ssm_beta` (`:410`, `:421`) | 2560 → 48 |
| `layer.linear_attn.out_proj` | GDN `ssm_out.weight` → `out` (`:471`) | 6144 → 2560 |
| `layer.self_attn.q/k/v_proj`, `o_proj` | QSA indexer/K/V/Q and output (`:1297+`, `:1486`) | 2560 → 12288/512, 6144 → 2560 |
| `layer.mlp.gate` | MoE router (`moe_route:505`, window `:552`) | 2560 → 512 |
| `layer.mlp.shared_expert.{gate,up,down}_proj` | shared expert (`:592`) | 2560→640, 640→2560 |

Still worth a final read of `looped_qwen38_flash.py` for the engine-layer → step offset before enabling T=2;
the shapes above remove the projection-level ambiguity.

### B. Workspace entry + cross-pass mixer (2-pass loop)
Insert in the existing opt-in driver `src/core/verify.cpp:2591-2638`:
- Before pass 1 (`:2608-2619`), call `launch_entry_norms(prev=r_out0, anchor=r_in)` then
  `launch_workspace_entry` to write the pass-1 input residual `R_`.
- Per core step inside the replay loop (`:2620-2626`), call `launch_mixer_norm` +
  `launch_cross_pass_mixer` on the step input.
- LoopCD at `:2630-2638` already exists; change `omega` from hard-coded `0.15f` to the value from
  the checkpoint config once the adapter drives the loop.
- All scratch (cat, rms_anchor, u) must be allocated in `fn_loop_prepare()` (`:336-352`) BEFORE
  `cudaStreamBeginCapture` at `:2932`; the header never allocates.

### C. Gating
- Everything above is gated on `fn_loop_adapter() != nullptr` AND the pass index ≥ 1.
- T=1 must launch nothing new: prove byte-identity with `fn_loop_adapter()` set and
  `STRATA_FN_LOOP_LANES=0`.
- Gate scripts: PPL `lab/strata/ppl.py` (|ΔPPL| ≤ 0.3 % vs same-day base, bad=0, target_match=1.0);
  paired tok/s `tools/prove_flag_ab.sh`; deploy template `tools/gdn_window_gated_deploy.sh`.
  No greedy SHA gate (box is not token-reproducible).

### Final gate numbers (2026-12-02 00:34 UTC)
- PPL: base 10.227824, T1 10.174649, T2 10.351057; lanes-only control 10.164569.
  No-LoRA spread 10.1646–10.2278; T2 sits ~0.12 above it ⇒ real quality change, no lossless gate.
- Bench (fixed 256-token completions, so no token-count delta is measurable with this bench config):
  base short 56.1/71.2/61.0, T1 56.6/65.0/59.4, T2 57.8/61.0/59.7 tok/s;
  turn1/2/3 base 49.5/55.9/55.5, T1 50.2/53.1/56.4, T2 49.5/51.8/55.8 tok/s. No clear T2 win.
- Decision: **do not adopt T2**; adapter remains opt-in and off. Deployed binary unchanged (`c43f7660…`).
- Production `strata-flashnext` restored: active, enabled, `/health` OK (`flashnext-attn-ab`, ctx 204800).

## FINAL 2026-12-02 07:20 UTC — deployed default-off, active loop blocked
- Deployed binary `strata-loopadapter-2b51f69f9895` (old `c43f…` preserved), adapter mounted at
  `/adapters/looped-flashnext`, service active+enabled, `/health` OK. Default PPL 10.227824, bad=0, tm=1.0.
- Per-device adapter upload fixed the GPU-1 memory fault. Dimension clamps added. Parts bitmask
  `STRATA_FN_LOOP_PARTS` (1=LoRA, 2=entry, 4=mixer) added for diagnosis and left in place.
- **Blocker**: with the 2-GPU `--layer-split 25` config, activating the 2-pass loop produces non-finite
  logits at position 0 even with `STRATA_FN_LOOP_PARTS=0` (zero adapter math). So the loop-lane state carve
  is incompatible with per-stage split execution. The loop remains disabled in the service config.
- **Correct fix**: port the upstream `alesha-pro/Strata@feat/looped-qwen4exp` implementation:
  `build_loop_schedule()` / `build_loop_itinerary()`, per-pass isolated GDN/QSA state slots, pinned-host
  `m_prev` crossing, pre-folded gates, shared-expert LoRA, and `--pipeline-windows` off. The current
  `--loop-adapter` CLI + loader + device kernels are compatible; the driver/state layer is what must be ported.

## Hard rules in force
GPU jobs only via `/root/gfx-build/.klab-host/lab/gpurun`; one at a time. Never stop/restart :8000
without the explicit OK (granted this session, but the GDN proof was still using the GPU when this
note was written). No commits/pushes. Record outcomes only with `rag note`.
