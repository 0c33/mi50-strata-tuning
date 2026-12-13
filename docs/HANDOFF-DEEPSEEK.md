# DeepSeek-V4.1-Flash-1017 on 2x MI50 (gfx906) - handoff

## 0. UPDATE 2026-10-24/25: Project Maya is the engine now (~10 tok/s decode, 47-89 tok/s prompts, agents 5 tasks pass)

The sections from 1 on are the 2026-10-23 Xolotl state (7.2 tok/s); they still hold for Xolotl. New since then:

| What | Where |
|---|---|
| **Maya** (mw00/project-maya v1.1.27) + gfx906 port (= upstream PR #397's edits: wave64 list, sdot4) + my changes: Engram reads without readahead on Linux (`DS4_EG_RANDOM`, src/ds4/ds4_engram_io.hpp), pack_gguf.py `--engram-meta` (Engram hash params + dspark geometry from a metadata GGUF) and `--partial-split` | `src/maya-port` (git diff there), binary `build-906/maya-ds4`, build `build/build-maya-906.sh <tag> [targets]` |
| **Strata 0.2.4.2 dsv41** (Strata's port of Maya v1.1.17) + Maya's wave64 layer transplanted | `src/Strata-0242`, `build/strata-dsv41-wave64-port.py`, `build/build-strata-dsv41-906.sh`; **must run with `--cpu-threads 10`** (it starts 28 threads on the 12-core cpuset: 1.8 tok/s) |
| Xolotl upstream 9f693fd + port patch | `src/Xolotl-port2` (slower than the old port on gfx906: prefetch dummy-DMA skip; keep `src/Xolotl-port`) |
| Models | ISTA-DASLab GSQ-RCO **IQ1_M** (default) and IQ2_XXS: `models/ds41-ista/{IQ1_M,IQ2_XXS}`; shared: Engram IQ4_NL 110.6 GB, unsloth DSpark Q8_0, UD shard-1 metadata (`shared/`, `engram/` = symlink folder); Maya-XS shards 1-3 + its drafter dspark-xs2: `models/ds41-maya` (Engram from ISTA's IQ4_NL). All SHA-256 verified (`*.sha256ok`) |
| Packs (index + tokenizer, no weights) | `<set>/maya-ds4` (`maya-pack.sh`), `<set>/strata-dsv41` (`strata-dsv41-pack.sh`); the engine keeps `lane-times.txt`, `expert-profile.bin`, `slots/` in its pack |
| Serve | `serve-maya.sh` (container `maya`, `PUBLISH` default 127.0.0.1:8171, `CFG` default the IQ1_M config); **`deepseek-maya.service`** (installed, NOT enabled; `/etc/default/deepseek-maya`: CFG=maya-ds4-ista-iq1m-prod.json, PUBLISH=0.0.0.0:8000; `Conflicts=` strata-flashnext + vllm-qwen38) - `systemctl start deepseek-maya` switches production to DeepSeek, `systemctl start strata-flashnext` switches back |
| Production config | `configs/maya-ds4-ista-iq1m-prod.json`: `--tp 2` (falls back to a layer split: card 0 layers 0-19, card 1 20-39 + head), 256k context (KV 0.15 + 0.10 GB), `--reserve-mib 1024`, `--dspark none`, CPU lane 10 threads (Maya's own pick; 12 was slower), `MAYA_DS4_SLOT_KEEP=1` |
| Bench / tools | `bench/mds_dec_arm.sh <maya|strata> <tag> <cfg> [lens]`, `bench/ds_cmp_queue.sh` (evicts the page cache with `bench/evict.py` + clears slots per arm), `bench/maya_ppl.sh` / `bench/ds41_ppl.sh` (same 3k ids `data/ppl/ppl3k.*`), `bench/ioprobe.py`, `bench/stallcatch.py`, `bench/gguf_types.py` |

Results (75 W caps, ROCm 7.14; decode = medians over 3 reps after a 256-token warm-up, page cache evicted first):

| Engine / model | 4k prose | codegen | codeedit | prompt read (4k / 271 / 1384 tok) | PPL (3k ids) |
|---|---:|---:|---:|---|---:|
| Xolotl old port, XQ v2, route-bias 0.5/0.3 (D2/X0, no warm-up protocol) | 7.07 | - | - | 36 / - / - | 5.60 |
| Xolotl, XQ v2 exact routing | - | - | - | - | 5.21 |
| Xolotl, XQ v2, route-bias 1.0/0.6 | 8.97 | - | - | - | 7.89 (+51%: rejected) |
| **Maya, ISTA IQ1_M** | **9.96** | **9.97** | 9.24 | **71.9 / 14.9 / 46.2** | 5.61 |
| Strata dsv41 (--cpu-threads 10), ISTA IQ1_M | 8.48 | 9.18 | 10.13 | 40.4 / 8.8 / 9.4 | - |
| Maya, Maya-XS (IQ1_S, Q8_0 dense) | 8.44 | 9.53 | 9.48 | 58.4 / 17.4 / 4.5 (CPU lane took a 1.4k prompt) | **5.47** |

- Maya with DSpark (dspark-xs2): ~neutral here (79-92% drafts kept, ~2.2 tokens a pass; the CPU lane pays for the verify
  windows; the drafter's 4.25 GB of VRAM cost ~600 experts). `DS4_PROF=1` warm token: attention 28 + routing/shared 11 +
  experts 10 ms on the GPUs + **40 ms waiting for the CPU lane** (cold: 233 ms) - the CPU lane / page cache is the limit.
- Agents (opencode, Maya IQ1_M prod config): t1 362 s, t2 398 s, t3 365 s, t4 407 s with the stock Engram reader (stalls
  of 10-50 s: threads in folio_wait on mmap'd expert pages, NVMe itself fast - bench/ioprobe.py); with `DS4_EG_RANDOM`
  (default in this build): **t1 205 s, t4 324 s, no stall >= 8 s**; t5_longctx PASS 591 s but still had stalls of ~10-20 s.
- **2026-10-25 ~00:05 the HOST went down** 2 s into a cold IQ2_XXS 4k prompt read on Maya (41-54 C, 75 W, no TRIP, RAS 0/0;
  cause unknown). After the host reboot the caps read 190 W until the user restored 75 W on the host.
- Not done / next: IQ2_XXS on Maya (crash-time load), upstream PRs (Maya: Linux Engram readahead fix; Strata: wave64 +
  cpuset-aware CPU-lane threads), a Maya route bias (Xolotl's 0.5/0.3 costs +7.6% PPL but would raise VRAM hits a lot).

# (2026-10-23) Xolotl state - handoff for the next session

Written 2026-10-23 at the end of the previous session. The user starts a fresh session for this work and "wants
DeepSeek so badly": the target they named is **20+ tok/s decode**. Where things stand: it runs, ~**7.2 tok/s** decode.
Everything below comes from logged runs (`logs/NOTES.txt` has the run-by-run record; `REPORT.md` the full A/B report).

## 1. Ground rules (from the user; they still apply)

- Everything in Docker. **Never** modify/remove the host's ROCm 7.2.0 apt packages. **Never** touch `~/gfx906-vllm`.
  Ask before any apt change on the host. Builds in tmux, logged to a file. Every number from a logged run.
- **Thermal HARD RULE**: every GPU job runs under `/root/gfx-build/gpu-tune/safe-run.sh -l 80 -- <cmd>` (kills at 80 C);
  benchmark containers carry `--label gfxjob=1`; short runs, cool-downs (the harness waits for < 50 C). Keep 80 C.
- Never claim the user approved something they did not. Upstream PRs are not opened. Nothing is published to GitHub
  until the user says so (a bundle is ready locally: `publish/gfx906-moe-kit/`).
- Explain in short status updates while long jobs run; the user reads along.

## 2. Box and production state (2026-10-23)

- 2x Radeon Pro VII / MI50 16 GB (gfx906, wave64, no matrix cores), both PCIe **3.0** x16 (0000:85:00.0, 0000:88:00.0),
  no GPU peer access, NUMA node 1. LXC 114 (unprivileged, `/sys` read-only): cpuset 14-25 (12 cores of a Xeon
  E5-2680 v4, AVX2, no AVX-512), mems 1, MemTotal 64000 MiB (~62.5 GiB). NVMe: ~81 GB free (`df -h /`).
- **Power cap 75 W per card** (static, set on the host). The host guard `mi50-guard` is blind (its config still lists the
  old slots 06/09). Fix only the user can apply on the Proxmox host:
  `sed -i 's/^CARDS=.*/CARDS=auto/; s/^TARGET_C=.*/TARGET_C=76/; s/^HARD_C=.*/HARD_C=78/' /etc/default/mi50-guard && systemctl restart mi50-guard`.
  The container then requests a ceiling via `/root/gfx-build/gpu-tune/max_w` (now `75`). At 75 W decode runs at
  ~0.9-1.1 GHz of 1.7 (measured), so every engine here is clock-limited.
- **Production = `strata-flashnext.service`** (Qwen3.8-Flash-Next IQ3_S, best-quality build, LAN :8000, enabled at
  boot); `vllm-qwen38.service` is disabled at boot. DeepSeek needs both GPUs and most of the RAM, so **production must
  be stopped for DeepSeek work - ask the user first**, then `systemctl stop strata-flashnext`, and afterwards
  `systemctl start strata-flashnext` (check `curl -s 127.0.0.1:8000/v1/models`).

## 3. What exists

| What | Where |
|---|---|
| Model (IndrasMirror/DeepSeek-V4.1-Flash-1017-XQ-Uncensored, rev 9d3c01d8, **V2** 152 GB: ternary PTQ1_0 / Q2_0 / Q3_K experts, Q8_0 dense) | `models/ds41-1017/v2/V41-XQ-1017.gguf` (parts SHA-256 verified, joined), `rank-1017-085.bin` (hotness rank), `V41-XQ-1017.gguf.experts.json` |
| DSpark drafter (the checkpoint's MTP stack, draft experts Q2_K) | `models/ds41-1017/V41-MTP-Vision-1017.Q2_K.gguf` |
| Tokenizer | `models/ds41-1017/tokenizer/` |
| Engram tables (deepseek-ai/DeepSeek-V4.1-Flash-1017 rev 1bae0e10, shards 47/48, 203 GB, SHA-256 verified) | `models/ds41-1017-engram/` (read in place through `model.safetensors.index.json`) |
| gfx906 port of Xolotl's engine (Indras-Mirror/Xolotl d4f6506 + llama.cpp 3cf03257 with `xolotl-ggml.patch`) | `src/Xolotl-port/`, binary `src/Xolotl-port/build-906/ds41_generate` (built 2026-10-22 with the fused ops) |
| Port changes, as patches | `publish/gfx906-moe-kit/patches/xolotl-d4f6506-gfx906-port.patch`, `xolotl-gfx906-argsort-after-xolotl-ggml.patch`; notes `build/xolotl/PORT-NOTES.txt` |
| Server launcher (Xolotl's `serve_ds41.py` = Strata's API server + DeepSeek template / DSML tool calls) | `serve-ds41.sh` (container `ds41`, API `127.0.0.1:8161/v1`, model `deepseek-v4.1-flash-1017`) |
| Engine wrapper with the env defaults | `src/Xolotl-port/tools/v41/serve/ds41-engine-gfx906.sh` |
| Configs | `configs/ds41-1017-gfx906.json` (arena 40 GiB, the default), `ds41-1017-gfx906-arena48.json`, `ds41-1017-gfx906-arena48c2.json` (arena 48 + conversation cache 2 GiB) |
| Bench | `bench/ds_dec_arm.sh <tag> <config>` (fresh engine, decode 4k x3, 128 tokens; engine env via `EXTRA_DOCKER="-e K=V"`), `bench/ds_queue.sh`, `ds_queue2.sh` (examples), `bench/abbench.py` (sends `presence_penalty: 0`; `WARMUP=N`; named prompts `codegen` / `codeedit`), `bench/smoke.py`, `bench/needle.py`, `agent/run_tasks.sh` (opencode 1.19.3, five repos) |
| Logs | `logs/ds41-engine.log*`, `logs/ds41-serve-*.log`, `logs/ds-queue*.log`, `logs/NOTES.txt` |

Image for building and running: `strata-gfx906:0.1.47-011c9e6` (mixa3607 ROCm 7.14 gfx906 base).

## 4. How to run, build, measure

```sh
# run (after the user's OK and `systemctl stop strata-flashnext`)
tmux new -d -s ds41 '/root/gfx-build/gpu-tune/safe-run.sh -l 80 -- /root/strata-ab/serve-ds41.sh 2>&1 | tee /root/strata-ab/logs/ds41-serve-run.log'
#   ready after ~125 s ("ready:" in the serve log); stop: docker stop ds41
# one measured arm (fresh engine; prints the engine's pass split)
EXTRA_DOCKER="-e STRATA_TIER_BATCH_PCIE=1.0" /root/strata-ab/bench/ds_dec_arm.sh D9-test ds41-1017-gfx906.json
# rebuild the engine (options are in build-906/CMakeCache.txt: STRATA_HIP_GFX906, STRATA_GGML_HIP, STRATA_DENSE=OFF,
# STRATA_BUILD_TESTS, STRATA_DSV41_FQ_OP, STRATA_DSV41_HC_MIX all ON/as listed) - in tmux, logged:
docker run --rm -v /root/strata-ab/src/Xolotl-port:/xsrc -w /xsrc strata-gfx906:0.1.47-011c9e6 \
  bash -c '/venv/bin/ninja -C build-906 -j 8 ds41_generate' 2>&1 | tee /root/strata-ab/logs/xolotl-build-N.log
# GPU parity tests (both pass on the MI50s): build-906/ptq1_0_cuda_test, build-906/test_ds41_transcode
```

`serve-ds41.sh` has `--ulimit core=0` since 2026-10-23: a crash of `ds41_generate` once wrote a 47 GB core dump into
`src/Xolotl-port/` (deleted).

## 5. Results so far (75 W, ROCm 7.14, greedy, decode after a 4k prompt, 128 tokens x3)

| Run | Build / setting | decode tok/s | prompt tok/s | pass split |
|---|---|---:|---:|---|
| D1 (2026-10-21 night) | unfused ops, LXC threads on node 0 | 2.8 / 4.4 | 31 | 0.5-0.76 s: dense 170-250 ms, tier 270-480 |
| **D2** (2026-10-22) | **`-DSTRATA_DSV41_FQ_OP=ON -DSTRATA_DSV41_HC_MIX=ON`**, LXC on node 1 | **7.19** (5.44 / 7.64 / 7.19) | 38.5 | 272-289 ms: dense 98-100, tier 152-172, draft 17; 2.10 tokens/pass |
| D3 | D2 + arena 48 GiB + conversation cache 2 GiB | 6.90 (5.59 / 7.01 / 6.90) | 40.6 | only file reads drop |
| D-tbp0.5 | D2 + `STRATA_TIER_BATCH_PCIE=0.5` (half the RAM misses on the CPU pool) | 4.91 | 38.1 | tier 258-288 ms: this Xeon's pool is slower than PCIe 3.0 |

Also (D1 build): smoke ALL OK (tool call, reasoning split, en/de/ar); agent task t4_logreport PASS in 637 s.
The D1 -> D2 gain (~2x) mixes the fused ops and the NUMA move; not separated.

Layout at start (log): card 0 = dense half (Q8_0 re-quantized to Q6_K at load, 5.86 GB) + DSpark (2.91 GB) + ~607 VRAM
experts; card 1 = remote expert tier, 1,648 experts (13.65 GiB); RAM arena 40 GiB = 4,617 experts; file tier (NVMe)
9,095 experts. 15,360 routed experts in all (40 layers x 384), ~8.7 MB each.

## 6. Where the time goes (D2) and the ceiling

- **Expert tier ~150-170 ms/pass**: per 128 tokens ~27.5k expert uses hit VRAM / the remote card, **~8.2-8.5k are copied
  from the RAM arena over PCIe** (~64-66 per token, ~570 MB/token, ~50 ms/token at PCIe 3.0), 200-1,100 come from NVMe.
- **Dense half ~100 ms/pass**, single card: 5.86 GB of Q6_K weights read once per pass would take ~7 ms at HBM speed -
  it is ~14x off, bound by the number of small ggml graph nodes (Xolotl's docs: ~17k kernels per token before fusion).
  The two fused ops halved it (~200 -> ~100 ms).
- **Drafter 17 ms/pass**; DSpark gives 2.10 tokens/pass on this prose prompt. Upstream reports a median of 2.99
  tokens/pass on code/agent text (RTX 4090) - **measure on code too** (`abbench.py ... decode codegen codeedit`).
- Reference (model card, RTX 4090 24 GB + 90 GB RAM, 60 GiB arena, PCIe 4.0, Linux): served decode with DSpark
  23-26 tok/s, exact one-shot 12-13 tok/s, prefill ~240 tok/s at 8K.
- **20+ tok/s is not reachable on this box with software alone.** Rough projection from the split: dense fusion work
  -> ~9-10 tok/s; + faster PCIe use -> ~10-12. Hardware: 2x MI50 32 GB (more resident experts) -> ~13; + a PCIe 4.0 host
  -> ~20 only together with the dense work. Raising the power cap (guard) helps every GPU part.

## 7. Already checked - do not repeat

- Bigger RAM arena (48 GiB): no decode gain (D3).
- CPU pool for RAM misses (`STRATA_TIER_BATCH_PCIE` < 1): slower on this CPU (D-tbp0.5).
- `STRATA_SERVE_STEP_MAX=768 STRATA_SERVE_PASS_BIAS=1`: the upstream "quick path" is for **prompt reading** of short
  turns (KL 0.10-0.15), not decode. The wrapper keeps the exact defaults (96 / 0).
- `--remote-device` takes **one** card only (an int); a 3rd/4th card would need engine work.
- `STRATA_DEC_PROF=1` prints only for the one-token `step` path, not for `--serve` (use the default "pass split" line).
- Other DeepSeek-V4.1 engines (checked on HF 2026-10-22): lxe/dsx (Rust+CUDA; 2x RTX 3090 + 128 GB RAM ~29 tok/s; its AMD
  path targets MI325X only), Lucebox ROCMFP (R9700 / Ryzen AI Max), antirez ds4 (Metal), kaushikvira GSQ-agentic (163 GiB +
  2x 95 GiB Engram, does not fit). None runs on gfx906.

## 8. Next steps, ranked

1. **Cheap knob sweep (~1 h, logged arms via `ds_dec_arm.sh`)**: DSpark depth / confidence (`STRATA_DSPARK_DEPTH`=4,
   `STRATA_DSPARK_CONF`=0.6 now), the cache-aware routing strength (`--route-bias 0.5`, `--route-bias-file 0.3` now -
   stronger = fewer PCIe copies, lossy: measure quality), and decode on the code prompts.
2. **Profile the dense half** (`STRATA_DENSE_PROF=1`, `STRATA_ENG_PROF=1` exist in `tools/v41/engine/`): node count and
   the top op types per pass; then fuse more of them for gfx906 the way FQ_OP / HC_MIX did (kernels in
   `xolotl-ggml.patch`'s `dsv4-hc.cu`; any shuffle must stay <= 32 lanes or be width-64 aware).
3. **PCIe efficiency**: the arena is pinned with 4 KiB pages (`STRATA_NO_LARGEPAGES=1`; THP was too slow to pin on the
   reference box). Measure H2D throughput from it vs a 2 MiB-page buffer; if huge pages help, that needs host settings
   (`vm.nr_hugepages`) - the user's call.
4. **Engine work**: use card 1's own PCIe link for arena misses as well (today card 1 serves a fixed remote set).
5. Check upstream first: `git -C src/Xolotl-port fetch` (the port is on d4f6506; newer commits may help or conflict).
6. Hardware options to put to the user (only with numbers): MI50 32 GB cards, a PCIe 4.0 platform (e.g. EPYC
   Rome/Milan with 8-channel DDR4, which would also make the CPU pool useful), airflow for the passive cards.

## 9. Gotchas met on the way

- Strata's MMQ copy must get `GGML_CUDA_USE_GRAPHS` whenever ggml-hip builds with `GGML_HIP_GRAPHS`, else the two
  disagree on `ggml_backend_cuda_context`'s layout and the first prompt batch corrupts the heap
  (`malloc(): invalid size (unsorted)`). Fixed in the port's CMakeLists.
- **Watchdog trips on a sensor read**: twice (2026-10-21 16:45, 2026-10-22 23:59) safe-run could not read card 1's HBM
  sensor (`temp3_input`) once and stopped the running server (exit 5; the systemd units keep it down on purpose). Both
  times the card was fine afterwards. Check `journalctl -u strata-flashnext` / `gpu-tune/safe-run.log` for `TRIP`; if the
  sensors read normally again, `systemctl reset-failed strata-flashnext && systemctl start strata-flashnext`.
- `serve_ds41.py` (Xolotl's older server) has no `--no-api-key`.
- `--ulimit memlock` is refused in the LXC (8 MiB cap); ROCm pins through KFD anyway - do not add it.
- Hugging Face: hf_xet downloads used 2+ GB RAM and evicted page cache; files > 50 GB refuse plain HTTP in `hf` -> use
  `dl-curl.sh <repo> <rev> <file> <dir>` (resumable curl in a throttled scope).
- `pkill -f` patterns can match your own shell (exit 144): use bracket patterns or exact `ps` fields.
- Strata's (not Xolotl's) server adds the model card's `presence_penalty 1.5` to requests that leave it out, which turns
  Flash-Next's two-card pipelined decode off - the harness now sends `presence_penalty: 0`.
