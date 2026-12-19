"""Project root resolution. All scripts chdir to ROOT and use relative paths (raw/, series/, sim/, results/, figs/)."""
import os
ROOT = os.environ.get('SCOPE_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)
for d in ['raw', 'raw_azure', 'raw_ghcp', 'raw_lmm', 'series', 'sim', 'results', 'results/fc', 'results/fc_sim', 'results/fc_az', 'results/fc_tuned', 'results/fc_ctx', 'figs']:
    os.makedirs(d, exist_ok=True)
DEVICE = os.environ.get('SCOPE_DEVICE', 'cpu')          # 'cuda' to run foundation models on GPU
THREADS = int(os.environ.get('SCOPE_THREADS', '2'))
