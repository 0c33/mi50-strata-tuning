# mi50-strata-tuning: how Strata was tuned on 2x AMD MI50 (gfx906)

The harness, configs, raw results and notes behind the Strata gfx906 build in
[0c33/mi50-strata](https://github.com/0c33/mi50-strata): Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash (Xolotl / Maya),
Inkling-2-Mini and Hy4-Flash on two 16 GB MI50 / Radeon Pro VII cards (Oct-Dec 2026). Every number in the notes comes
from a run logged here.

| Path | What it holds |
|---|---|
| `bench/` | A/B and decision harness: paired decode/prefill benches (`abbench.py`, `dec_ctx.py`, `ctx_append.py`), the `pf_decide*.py` prefill-config searches, clock sampling, PPL and needle checks, KV parking probes, prompt sets. |
| `configs/` | Engine configs tried along the way (`pf*` prefill searches, `strata-final-*`, DeepSeek `ds41-*`, Hy4/Flash Next variants). |
| `results/` | Raw JSONL results and per-run GPU sensor CSVs of the October A/B rounds. |
| `agent/` | The coding-agent benchmark: opencode in Docker against the local server, five tasks (bug fix, feature, rename, log report, long context). |
| `serve/` | Serve, pack and download scripts for Strata, Avalon, Maya, Xolotl DeepSeek and Qwen3.6. |
| `scratch/` | Later lab work: `hy4/` (Hy4-Flash windows, PMC profiles, run outputs), `p5b`-`p8` (Flash Next prefill/decode passes), `ppl/` (perplexity gates), `tools/` (MTP calibration, expert/ISA tools), Inkling serve/tokenizer checks, `nvme_bench.cpp`. |
| `flashnext-expert-kernels/` | Dec 2026: decode-time expert kernels of Flash Next on gfx906 (1.8-2.0 ms of each decode window): handoff, plan, a parity/timing test for all five expert formats, the production kernel with a one-block-ahead gate/up load, and the wave64 kernel with its two bugs fixed. |
| `inkling/` | Inkling-2-Mini production package notes and serve scripts. |
| `docs/` | `REPORT.md` (October Strata report) and the DeepSeek-V4.1 handoff. |
| `notes/` | Research notes (Flash Next speed, prefill ideas), the December performance plan, reports. |
| `planner-tools/` | Small log/bench summarizers. |

Paths inside the scripts point at this box (`/root/strata-ab`, `/root/gfx-build`); adjust them for yours. Every GPU job
here ran under the thermal watchdog from [mi50-gpu-tune](https://github.com/0c33/mi50-gpu-tune).

Related: [mi50-strata](https://github.com/0c33/mi50-strata) (engine), [gfx906-moe-kit](https://github.com/0c33/gfx906-moe-kit)
(recipes and patches), [mi50-vllm-lab](https://github.com/0c33/mi50-vllm-lab) (vLLM + kernel lab).
