"""Step 3: compare measured TTFT on the GPU with the fluid-queue simulator driven by the same replayed request stream.
Queueing delay (measured) = TTFT - unloaded TTFT(ctx) from the profile; SLO violation = queueing delay > T_q.
Usage: python compare_sim_real.py ../results/replay_Z_code_L15_s6_*_gpu.csv [--tq 2]"""
import argparse, glob, json, os, re, sys, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--profile', default='gpu_profile.json'); ap.add_argument('--tq', type=float, default=2.0)
ap.add_argument('--out', default='sim_vs_real.csv')
ap.add_argument('--long-profile', default=None, help='decode-only profile at long context (profile_vllm.py --decode-ctx L --decode-only); '
               'if given, decode cost per token grows linearly with context: R(ctx) = R + (P/D_long - R) * ctx / L')
ap.add_argument('--long-ctx', type=int, default=6000); a = ap.parse_args()
files = sorted(set(os.path.abspath(f) for x in a.files for f in glob.glob(x))); prof_path = os.path.abspath(a.profile); a.long_profile = os.path.abspath(a.long_profile) if a.long_profile else None; out_path = os.path.abspath(a.out)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scope'))
from sim_core import fluid  # noqa: E402  (changes the working directory to the project root)
prof = json.load(open(prof_path)); P, R, b0 = prof['prefill_tok_s'], prof['R_DEC'], prof['ttft_intercept_s']; mu = prof['mu_work_tok_s']
rows = []
for f in files:
    d = pd.read_csv(f).dropna(subset=['ttft']); pol = re.search(r'_s[0-9.]+_(.+)_gpu\.csv$', f).group(1)
    q_meas = np.maximum(d.ttft - (b0 + d.ctx / P), 0)
    S = int(np.ceil(d.t.max())) + 1; sec = d.t.astype(int).to_numpy()
    if a.long_profile:
        D_long = json.load(open(a.long_profile))['decode_tok_s']; R_long = P / D_long
        Rc = R + (R_long - R) * np.clip(d.ctx.to_numpy() / a.long_ctx, 0, 1)
        w = d.ctx.to_numpy() + Rc * d.gen.to_numpy()
    else:
        w = (d.ctx + R * d.gen).to_numpy()
    arr = np.bincount(sec, weights=w, minlength=S); B = fluid(arr, np.full(S, mu)); q_sim = B[sec] / mu
    # wait-before-service version (as in sim_rlb): backlog at the start of the second + earlier arrivals in that second
    Bprev = np.concatenate([[0.0], B[:-1]]); before = pd.Series(w).groupby(sec).cumsum().to_numpy() - w
    q_wait = (Bprev[sec] + before) / mu
    per = pd.DataFrame({'j': d.j, 'm': q_meas > a.tq, 's': q_sim > a.tq, 'w': q_wait > a.tq}).groupby('j').mean()
    rows.append(dict(file=os.path.basename(f), policy=pol, n=len(d), viol_measured=float((q_meas > a.tq).mean()), viol_sim=float((q_sim > a.tq).mean()),
                     viol_sim_wait=float((q_wait > a.tq).mean()),
                     p95_queue_measured=float(np.quantile(q_meas, .95)), p95_queue_sim=float(np.quantile(q_sim, .95)),
                     p95_queue_sim_wait=float(np.quantile(q_wait, .95)),
                     interval_corr=float(per.m.corr(per.s)) if per.m.std() > 0 and per.s.std() > 0 else float('nan'),
                     interval_corr_wait=float(per.m.corr(per.w)) if per.m.std() > 0 and per.w.std() > 0 else float('nan')))
R_ = pd.DataFrame(rows); print(R_.round(4).to_string(index=False)); R_.to_csv(out_path, index=False)
