"""Cross-platform runner (Windows Anaconda Prompt, Linux, WSL2).

  python run_all.py                      # download + all stages, CPU
  python run_all.py --device cuda        # foundation models and neural baselines on the GPU
  python run_all.py --stages 5,6         # only some stages (1..6); 0 = download
  python run_all.py --list               # show the stages and their commands

Every stage is resumable: finished forecast files are skipped when a stage is re-run.
A log of each stage is written to results/log_stage<k>.txt.
"""
import argparse, os, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
SCOPE = os.path.join(ROOT, 'scope')
TR = 'Z_code,Z_conv,G_all,L_mm'
FMS = 'snaive,autoets,chronos-bolt-small,moirai-2.0-small,chronos-2,tirex'

# (script, args, extra env, stdout file or None)
STAGES = {
    1: ('preprocessing', [('make_series.py', []), ('make_azure.py', []), ('make_requests.py', []),
                          ('ghcp_extract.py', []), ('make_ghcp.py', []), ('make_lmm.py', [])]),
    2: ('BurstGPT forecasting benchmark', [('run_fm_stats.py', ['1h,15min,5min']), ('run_nn.py', ['1h,15min,5min']),
                                          ('evaluate.py', []), ('dm_test.py', []), ('conformal_sim.py', [])]),
    3: ('external traces (Azure 2024, Copilot 2026, Azure multimodal)', [('run_azure.py', []), ('eval_azure.py', [])]),
    4: ('robustness: tuned baselines + seeds, fine-tuning, context ablation',
        [('tune_nn.py', ['1h', 'lgbm,dlinear,nhits,patchtst']), ('eval_tuned.py', []),
         ('ft_chronos2.py', ['1h,15min']), ('ablate_ctx.py', []), ('figs.py', [])]),
    5: ('request-level provisioning study',
        [('run_sim_fc.py', [TR, FMS]), ('make_ewma.py', []), ('run_policies2.py', [TR]),
         ('summ_policies2.py', [], {}, 'results/summary2.txt'), ('fig_sim2.py', [])]),
    6: ('sensitivity (SLO threshold 1 s / 5 s, replica granularity 5 / 20)',
        [('run_policies2.py', [TR, '_tq1'], {'SCOPE_TQ': '1'}), ('run_policies2.py', [TR, '_tq5'], {'SCOPE_TQ': '5'}),
         ('run_policies2.py', [TR, '_l5'], {'SCOPE_LNOM': '5'}), ('run_policies2.py', [TR, '_l20'], {'SCOPE_LNOM': '20'})]
        + [('summ_policies2.py', [t], {}, f'results/summary2{t}.txt') for t in ('_tq1', '_tq5', '_l5', '_l20')]),
}

HF = 'https://huggingface.co/datasets/lzzmm/BurstGPT/resolve/main/data'
AZ = 'https://github.com/Azure/AzurePublicDataset/releases/download/dataset-llm-2024'
DOWNLOADS = [
    ('raw/BurstGPT_1.csv', f'{HF}/BurstGPT_1.csv'),
    ('raw/BurstGPT_2.csv', f'{HF}/BurstGPT_2.csv'),
    ('raw/BurstGPT_3.csv', 'https://github.com/HPMLL/BurstGPT/releases/download/v2.0/BurstGPT_3.csv'),
    ('raw_azure/az2024_code.csv', f'{AZ}/AzureLLMInferenceTrace_code_1week.csv'),
    ('raw_azure/az2024_conv.csv', f'{AZ}/AzureLLMInferenceTrace_conv_1week.csv'),
    ('raw_lmm/lmm.csv.gz', 'https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLMMInferenceTrace_multimodal.csv.gz'),
]


def download():
    for rel, url in DOWNLOADS:
        fp = os.path.join(ROOT, rel)
        if os.path.exists(fp) and os.path.getsize(fp) > 0:
            print('ok   ', rel); continue
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        print('get  ', rel, '<-', url, flush=True)
        urllib.request.urlretrieve(url, fp + '.part'); os.replace(fp + '.part', fp)
    print('Copilot agent trace: downloaded and reduced day by day in stage 1 (ghcp_extract.py, needs curl).')


def run_step(step, env_base, log):
    script, args = step[0], step[1]
    extra = step[2] if len(step) > 2 else {}
    out = step[3] if len(step) > 3 else None
    env = dict(env_base, **extra)
    cmd = [sys.executable, '-X', 'utf8', script] + args
    tag = ' '.join(f'{k}={v}' for k, v in extra.items())
    print(f'--- {tag + " " if tag else ""}python {script} {" ".join(args)}', flush=True)
    log.write(f'\n--- {tag} {script} {" ".join(args)}  {time.ctime()}\n'); log.flush()
    if out:
        with open(os.path.join(ROOT, out), 'w', encoding='utf-8') as f:
            r = subprocess.run(cmd, cwd=SCOPE, env=env, stdout=f, stderr=subprocess.STDOUT)
        print(open(os.path.join(ROOT, out), encoding='utf-8').read()[-3000:])
    else:
        p = subprocess.Popen(cmd, cwd=SCOPE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in p.stdout:
            sys.stdout.write(line); log.write(line)
        r = p
        r.wait()
    if r.returncode != 0:
        sys.exit(f'FAILED: {script} {" ".join(args)} (exit {r.returncode}). Fix and re-run the same stage; finished parts are skipped.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu', help='cpu or cuda')
    ap.add_argument('--threads', type=int, default=4, help='CPU threads for torch/statsforecast')
    ap.add_argument('--stages', default='0,1,2,3,4,5,6', help='comma list; 0 = download')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        for k, (name, steps) in STAGES.items():
            print(f'{k} {name}')
            for s in steps: print('     ', ' '.join(f'{x}={y}' for x, y in (s[2] if len(s) > 2 else {}).items()), s[0], ' '.join(s[1]))
        return
    env = dict(os.environ, SCOPE_DEVICE=a.device, SCOPE_THREADS=str(a.threads), PYTHONIOENCODING='utf-8')
    os.makedirs(os.path.join(ROOT, 'results'), exist_ok=True)
    for k in [int(x) for x in a.stages.split(',')]:
        t0 = time.time()
        if k == 0:
            print('=== 0 download'); download(); continue
        name, steps = STAGES[k]
        print(f'\n=== {k} {name}  {time.ctime()}', flush=True)
        with open(os.path.join(ROOT, 'results', f'log_stage{k}.txt'), 'a', encoding='utf-8') as log:
            for s in steps: run_step(s, env, log)
        print(f'=== stage {k} done in {(time.time() - t0) / 60:.1f} min')
    print('\nAll requested stages finished. Compare with docs/RESULTS_reference.md.')


if __name__ == '__main__':
    main()
