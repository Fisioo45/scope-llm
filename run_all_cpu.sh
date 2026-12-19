#!/bin/sh
# Full pipeline (CPU or GPU for the foundation models: export SCOPE_DEVICE=cuda). Each stage is resumable:
# finished forecast files are skipped when a stage is re-run.
set -e; cd "$(dirname "$0")/scope"
export SCOPE_THREADS=${SCOPE_THREADS:-4}
stage() { echo "=== $1  $(date)"; }
stage "1 preprocessing"
python3 -I make_series.py; python3 -I make_azure.py; python3 -I make_requests.py; python3 -I ghcp_extract.py; python3 -I make_ghcp.py; python3 -I make_lmm.py
stage "2 BurstGPT forecasting benchmark"
python3 -I run_fm_stats.py 1h,15min,5min; python3 -I run_nn.py 1h,15min,5min
python3 -I evaluate.py; python3 -I dm_test.py; python3 -I conformal_sim.py
stage "3 external traces (Azure 2024, Copilot 2026, Azure multimodal)"
python3 -I run_azure.py; python3 -I eval_azure.py
stage "4 robustness: tuned baselines + seeds, fine-tuning, context ablation"
python3 -I tune_nn.py 1h lgbm,dlinear,nhits,patchtst; python3 -I eval_tuned.py
python3 -I ft_chronos2.py 1h,15min; python3 -I ablate_ctx.py
python3 -I figs.py
stage "5 request-level provisioning study"
python3 -I run_sim_fc.py Z_code,Z_conv,G_all,L_mm snaive,autoets,chronos-bolt-small,moirai-2.0-small,chronos-2,tirex
python3 -I make_ewma.py
python3 -I run_policies2.py Z_code,Z_conv,G_all,L_mm
python3 -I summ_policies2.py > ../results/summary2.txt; python3 -I fig_sim2.py
stage "6 sensitivity (SLO threshold, replica granularity)"
./run_sensitivity.sh
stage "done"
