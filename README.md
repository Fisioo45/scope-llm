# SCOPE: SLO-Calibrated Conformal Provisioning for LLM Serving

Code for the manuscript *"Dispatch-aware conformal GPU provisioning for large language model serving with zero-shot
time-series foundation models"*.

The repository reproduces every table and figure of the paper:

1. a forecasting benchmark of zero-shot time-series foundation models (Chronos-2, Chronos-Bolt, TimesFM 2.5, TiRex,
   Moirai 2.0) against statistical, gradient-boosting and neural baselines on LLM request traces;
2. **SCOPE**, which calibrates forecasts against the GPU replica count required by the latency SLO, under pooled,
   random and power-of-two-choices (JSQ(2)) dispatch;
3. a request-level fluid simulator with cost, SLO violations and block-bootstrap confidence intervals;
4. a replay of provisioning schedules on a real GPU with vLLM.

The traces are public and are downloaded by the scripts; they are not redistributed here.

## Folder layout

| Folder | Content |
| --- | --- |
| `scope/` | Pre-processing, forecasting benchmark, simulator, policies, summaries and figure scripts |
| `gpu/` | vLLM profiling, trace replay and simulator-versus-GPU comparison (needs a GPU) |
| `docs/theory.md` | Coverage statement for SCOPE and proof sketch |
| `docs/RESULTS_reference.md` | Numbers this code produced in the authors' environment, for comparison |
| `raw*/`, `series/`, `sim/`, `results/`, `figs/` | Created when the scripts run |

## 1. Installation

Linux or WSL2 (Ubuntu 22.04/24.04), Python 3.11–3.13.

```bash
# Main environment (forecasting + simulation)
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu without a GPU
pip install -r requirements-cpu.txt
pip install --no-deps uni2ts==2.0.0

# Separate environment for the vLLM validation only
python3 -m venv .venv-vllm && source .venv-vllm/bin/activate
pip install -r requirements-gpu.txt
```

On Windows (Anaconda Prompt) the same pipeline runs through `run_all.py`, since the `.sh` scripts need a Unix shell:

```bat
conda create -n scope python=3.13 -y
conda activate scope
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements-cpu.txt
pip install --no-deps uni2ts==2.0.0
python run_all.py --device cuda --threads 8      :: download + stages 1-6
python run_all.py --device cuda --stages 2,3     :: selected stages only (0 = download)
python run_all.py --list                         :: list stages and their commands
```

vLLM does not run on native Windows: start the server in WSL2 and keep the client scripts on Windows
(`localhost:8000` in WSL2 is reachable from Windows).

Environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `SCOPE_DEVICE` | `cpu` | `cuda` runs Chronos, TiRex and the neural baselines on the GPU |
| `SCOPE_THREADS` | `2` | Number of CPU threads |
| `SCOPE_TQ` | `2.0` | SLO: maximum queueing delay (s) |
| `SCOPE_LNOM` | `10` | Replica count that corresponds to the mean calibration load |
| `SCOPE_RDEC` | `5` | Cost of one generated token in prefill-token units |
| `SCOPE_STARTUP_MIN` | `2` | Start-up cost of each added replica (GPU-minutes) |
| `SCOPE_DISPATCH` | `pooled` | Dispatcher in the simulator: `pooled`, `rlb` (random) or `jsq2` (power of two choices) |

## 2. Data

```bash
./download_data.sh     # BurstGPT, Azure LLM inference 2024 (code/conversation), Azure multimodal trace (~2.3 GB)
```

The GitHub Copilot coding-agent trace (June 2026, 7 archives, ~2.7 GB) is downloaded day by day by
`scope/ghcp_extract.py`; only timestamps and token counts are kept and each archive is deleted afterwards.

## 3. Full pipeline

```bash
export SCOPE_DEVICE=cuda SCOPE_THREADS=8
./run_all_cpu.sh 2>&1 | tee run_all.log
```

Every stage resumes where it stopped (finished forecast files are skipped). Approximate run times:

| Stage | What it does | 2-core CPU | With an RTX 4060 |
| --- | --- | --- | --- |
| 1 | Pre-processing (series, request streams) | ~30 min (incl. Copilot download) | same |
| 2 | BurstGPT benchmark: 19 models × 36 series, DM tests, conformal | ~5 h | ~1–1.5 h |
| 3 | External validation on Azure 2024, Copilot 2026, Azure multimodal | ~1.5 h | ~20 min |
| 4 | Tuned baselines with 3 seeds, fine-tuning, context ablation | ~6 h | ~1.5 h |
| 5 | Request-level study: forecasts + all policies (4 traces) | ~3 h | ~1 h |
| 6 | Sensitivity: SLO 1/5 s, replica scale 5/20 | ~2 h | same (CPU) |

Dispatch study (Section 6.3 of the paper):

```bash
cd scope
SCOPE_DISPATCH=rlb  python3 -I run_policies2.py Z_code,Z_conv,G_all,L_mm _rlb
SCOPE_DISPATCH=jsq2 python3 -I run_policies2.py Z_code,Z_conv,G_all,L_mm _jsq2
python3 -I summ_policies2.py _rlb && python3 -I summ_policies2.py _jsq2
```

SCOPE and the reactive policy with one parameter each tuned on the calibration day (Section 6.4, about one minute per dispatcher):

```bash
python3 scope/compare_tuned.py jsq2   # -> results/tuned_jsq2.csv
python3 scope/compare_tuned.py rlb    # -> results/tuned_rlb.csv
```

## 4. Request-level study (`scope/`)

| Script | Role |
| --- | --- |
| `sim_core.py` | Per-second fluid queue; SLO-required capacity Y*; SCOPE bounds |
| `sim_core_ext.py` | Start-up cost, Mondrian SCOPE (load level / hour of day), BACC and Poisson-queue baselines |
| `sim_rlb.py` | Per-replica queues with random and JSQ(2) dispatch; dispatch-matched target |
| `run_sim_fc.py`, `make_ewma.py` | 0–55 min ahead forecasts of the 5-minute work series |
| `run_policies2.py` | All policies; parameters are chosen on the calibration window only |
| `summ_policies2.py`, `fig_sim2.py` | Cost relative to reactive + 6-h block-bootstrap 95% CIs; figure |
| `compare_tuned.py` | SCOPE and reactive, both tuned on the calibration day, under JSQ(2) or random dispatch |
| `run_sensitivity.sh` | SLO threshold and replica-scale sensitivity |
| `make_paper_figs.py` | Figures 1–5 of the paper (PDF, EPS, 800-dpi TIFF) |

The decode-weight sensitivity changes the work series, so forecasts are regenerated:

```bash
SCOPE_RDEC=10 SCOPE_FCSIM=results/fc_sim_r10 python3 -I run_sim_fc.py Z_code,Z_conv,G_all,L_mm snaive,autoets,chronos-2
SCOPE_RDEC=10 SCOPE_FCSIM=results/fc_sim_r10 python3 -I make_ewma.py
SCOPE_RDEC=10 SCOPE_FCSIM=results/fc_sim_r10 python3 -I run_policies2.py Z_code,Z_conv,G_all,L_mm _r10
python3 -I summ_policies2.py _r10
```

## 5. GPU validation (RTX 4060, 8 GB)

Measures replica capacity and the decode/prefill cost ratio on real hardware, compares simulated and measured SLO
violations on the same request stream, and replays each policy's per-replica share on a real GPU.

```bash
source .venv-vllm/bin/activate
# Terminal 1: server
vllm serve Qwen/Qwen2.5-1.5B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000 --no-enable-prefix-caching

# Terminal 2
cd gpu
python profile_vllm.py                         # -> gpu_profile.json (prefill/decode rate, R_DEC, mu)
python profile_vllm.py --decode-only --decode-ctx 6000   # long-context decode rate (Copilot)
cd ../scope && python3 -I export_schedule.py Z_code --theta 1 --lead 15 --start-h 6 --hours 1 && cd ../gpu
for p in scope_chronos2 reactive ewma_ucb static_peak; do
  python replay_vllm.py ../results/replay_Z_code_L15_s6.npz --policy $p
done
python compare_sim_real.py "../results/replay_Z_code_L15_s6_*_gpu.csv"   # -> sim_vs_real.csv
```

Schedules matched to random dispatch (they need the `_rlb` run of the dispatch study):

```bash
cd ../scope
python3 -I export_schedule.py Z_code --theta 1 --lead 15 --start-h 6  --hours 1 --matched
python3 -I export_schedule.py Z_code --theta 1 --lead 55 --start-h 18 --hours 1 --matched
cd ../gpu
for w in L15_s6 L55_s18; do for p in scope_matched reactive_matched; do
  python replay_vllm.py ../results/replay_Z_code_${w}_matched.npz --policy $p
done; done
python compare_sim_real.py "../results/replay_Z_code_*_matched_*_gpu.csv" --out sim_vs_real_matched.csv
```

- Each replay takes one hour of wall-clock time.
- Prompts are random token sequences and prefix caching is disabled, so cache hits do not inflate throughput.
- Copilot contexts are truncated to 6,000 tokens (`--max-ctx 6000`); `--match-load` restores the offered work. It is used for the Copilot window only.
- `--dry-run` prints the number of requests and the load without contacting the server.
- `mock_server.py` imitates the server for testing the scripts without a GPU.

`export_schedule.py` uses the settings selected by `run_policies2.py`, so stage 5 must run first.

## 6. Outputs used in the paper

| File | Content |
| --- | --- |
| `results/metrics_all.csv`, `ranks_wql.csv`, `dm_tests.csv` | BurstGPT accuracy, ranks, significance tests |
| `results/azure_metrics.csv` | Accuracy and coverage on the external traces |
| `results/metrics_with_tuned.csv`, `ablation_ctx.csv` | Tuned baselines, context ablation |
| `results/policy_summary2*.csv`, `summary2*.txt` | Cost ratios, confidence intervals, violations (pooled, `_rlb`, `_jsq2`, sensitivity) |
| `results/tuned_jsq2.csv`, `results/tuned_rlb.csv` | Both policies tuned on the calibration day |
| `gpu/gpu_profile.json`, `gpu/sim_vs_real.csv`, `gpu/sim_vs_real_matched.csv` | GPU profile and simulator validation |
| `figs/paper/*` | Paper figures |

## Data sources

BurstGPT (Wang et al., KDD 2025); Azure LLM inference traces 2024 and Azure multimodal trace (Azure Public Dataset);
GitHub Copilot coding-agent trace (Liu et al., 2026). Please cite the original trace papers when using them.

## License and citation

MIT License (see `LICENSE`). Citation metadata is in `CITATION.cff`; the archived release has a Zenodo DOI.
