"""Request-level policy study (round 3): all candidates are simulated once on the calibration (tuning) and test windows;
per penalty weight theta the setting with the lowest calibration cost is selected. Includes start-up cost, Mondrian SCOPE,
BACC and Poisson-queue baselines, EWMA+UCB, and hourly accounting for block-bootstrap confidence intervals.
Usage: python run_policies2.py <trace>[,<trace>...] [tag]   (env: SCOPE_TQ, SCOPE_LNOM, SCOPE_STARTUP_MIN, SCOPE_DISPATCH=pooled|rlb)"""
import os, sys, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np
import pandas as pd
from sim_series import FC_SIM
from sim_core import Trace, ystar, bounds_conformal, bounds_slo, replicas_from_bounds, STEP, TAU_GRID, HEAD_GRID, T_Q, L_NOM
from sim_core_ext import evaluate_full, groups_level, groups_hour, bounds_slo_mondrian, bacc_policy, queue_policy
DISPATCH = os.environ.get('SCOPE_DISPATCH', 'pooled')
if DISPATCH in ('rlb', 'jsq2'):   # random load balancing: per-replica queues for evaluation, BACC feedback and SCOPE's target
    from sim_rlb import TraceRLB as Trace, evaluate_full_rlb as evaluate_full, bacc_policy_rlb as bacc_policy, ystar_rlb
names = sys.argv[1].split(','); TAG = sys.argv[2] if len(sys.argv) > 2 else ''
THETAS = [0.1, 1.0, 10.0]; LEADS = [0, 1, 3, 6, 11]
CORE = {'chronos-2', 'autoets', 'ewma-0.5'}                      # models that also get the costlier ablation modes
EPS_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.2]; VB_GRID = [0.001, 0.003, 0.01, 0.03]; UCB_GRID = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8]
for nm in names:
    tr = Trace(nm); o, te0, y, n = tr.o, tr.te0, tr.y, len(tr.y); cal0 = tr.cal0; ys = ystar(tr); ys_pool = ys
    if DISPATCH in ('rlb', 'jsq2'): ys = ystar_rlb(tr, ys); print(nm, 'ystar_rlb ready', flush=True)
    tune = (cal0 + 12, te0); test = (te0 + 12, n - 11); ycal = y[cal0:te0]
    rows, hourly = [], []
    def add(pol, mode, k, par, r):
        lead = 5 * k; et = evaluate_full(tr, r, *tune, lead, T_Q); es = evaluate_full(tr, r, *test, lead, T_Q)
        rows.append(dict(policy=pol, mode=mode, k=k, param=par, tg=et['gpu_h'], tv=et['viol'], sg=es['gpu_h'], sv=es['viol'], sn=es['nreq'], p99=es['p99'], ups=es['ups']))
        hourly.append(np.stack([es['hg'], es['hv'], es['hn']]))
    def full(vals, k): r = np.full(n, np.nan); r[o + k] = vals; return r
    fcs = {fp.split('__')[1][:-4]: np.load(fp)['q'] for fp in sorted(glob.glob(f'{FC_SIM}/{nm}__*.npz'))}
    add('static_peak', '-', 0, None, np.full(n, np.ceil(ycal.max() / (STEP * tr.mu))))
    for k in LEADS:
        for h in HEAD_GRID:
            add('reactive', '-', k, h, np.ceil(h * np.roll(y, k + 1) / (STEP * tr.mu)))
            add('oracle', '-', k, h, np.ceil(h * y / (STEP * tr.mu)))
        for e in EPS_GRID: add('queue', '-', k, e, queue_policy(tr, k, e, T_Q))
        for mn, q in fcs.items():
            core = mn in CORE
            if mn.startswith('ewma'):
                lev = q[:, :, 4]; sc = (q[:, :, 8] - q[:, :, 4]) / 1.6061
                for c in UCB_GRID: add(mn, 'ucb', k, c, full(np.ceil(np.maximum(lev[:, k] + c * sc[:, k], 0) / (STEP * tr.mu)), k))
            gl = groups_level(q, k, o, int(np.searchsorted(o, te0))); gh = groups_hour(nm, o, k)
            add(mn, 'slo_fixed95', k, 0.95, full(replicas_from_bounds(tr, bounds_slo(tr, q, k, 0.95, 'slo', ys), k), k))
            if DISPATCH in ('rlb', 'jsq2') and core:   # SCOPE calibrated to the pooled target but deployed with random load balancing
                add(mn, 'slo_pooledtarget95', k, 0.95, full(replicas_from_bounds(tr, bounds_slo(tr, q, k, 0.95, 'slo', ys_pool), k), k))
            add(mn, 'slo_mlevel95', k, 0.95, full(replicas_from_bounds(tr, bounds_slo_mondrian(tr, q, k, 0.95, ys, gl), k), k))
            add(mn, 'slo_mhour95', k, 0.95, full(replicas_from_bounds(tr, bounds_slo_mondrian(tr, q, k, 0.95, ys, gh), k), k))
            for tau in TAU_GRID:
                add(mn, 'slo', k, tau, full(replicas_from_bounds(tr, bounds_slo(tr, q, k, tau, 'slo', ys), k), k))
                if core:
                    add(mn, 'slo_aci', k, tau, full(replicas_from_bounds(tr, bounds_slo(tr, q, k, tau, 'slo_aci', ys), k), k))
                    add(mn, 'slo_mlevel', k, tau, full(replicas_from_bounds(tr, bounds_slo_mondrian(tr, q, k, tau, ys, gl), k), k))
                    add(mn, 'split_static', k, tau, full(replicas_from_bounds(tr, bounds_conformal(tr, q, k, tau, 'split_static'), k), k))
                    if tau <= 0.9: add(mn, 'raw', k, tau, full(replicas_from_bounds(tr, bounds_conformal(tr, q, k, tau, 'raw'), k), k))
            if mn in ('chronos-2', 'ewma-0.5'):
                for vb in VB_GRID: add(mn, 'bacc', k, vb, bacc_policy(tr, q, k, vb, T_Q))
        print(nm, 'lead', k, len(rows), flush=True)
    C = pd.DataFrame(rows); C.to_csv(f'results/cands2_{nm}{TAG}.csv', index=False)
    np.savez_compressed(f'results/hourly2_{nm}{TAG}.npz', h=np.stack(hourly).astype('float32'))
    out = []
    for theta in THETAS:
        lam = theta * L_NOM / (0.01 * tr.req_per_h)
        C['tc'] = C.tg + lam * C.tv
        for (p, m, k), g in C.groupby(['policy', 'mode', 'k']):
            i = g.tc.idxmin(); b = C.loc[i]
            out.append(dict(trace=nm, theta=theta, policy=p, mode=m, delay_min=5 * k, param=b.param, cand=i, gpu_h=b.sg, viol_rate=b.sv / b.sn,
                            p99_delay=b.p99, ups=b.ups, cost=b.sg + lam * b.sv, lam=lam))
    pd.DataFrame(out).to_csv(f'results/policies2_{nm}{TAG}.csv', index=False); print(nm, 'saved', flush=True)
