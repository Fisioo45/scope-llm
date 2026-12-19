# Policy evaluation: each candidate (model, mode, lead, tau/headroom) is simulated once on the tuning and test windows;
# for each penalty theta, the tau/headroom with the lowest tuning-window cost is chosen and its test result reported.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from sim_core import *
FC = 'results/fc_sim'
names = sys.argv[1].split(','); ONLY = sys.argv[2].split(',') if len(sys.argv) > 2 else None; TAG = sys.argv[3] if len(sys.argv) > 3 else ''; THETAS = [0.1, 1.0, 10.0]; LEADS = [0, 1, 3, 6, 11]
MODES = ['raw', 'split_static', 'dccp', 'slo', 'slo_aci', 'slo_fixed95']
for nm in names:
    tr = Trace(nm); o, te0, y, n = tr.o, tr.te0, tr.y, len(tr.y); cal0 = tr.cal0; ys = ystar(tr)
    tune = (cal0 + 12, te0); test = (te0 + 12, n - 11); ycal = y[cal0:te0]
    def ev_r(r, rng): return tr.evaluate(r[rng[0]:rng[1]], rng[0], rng[1])
    def full(vals, k): r = np.full(n, np.nan); r[o + k] = vals; return r
    cands = []   # (policy, mode, k, param, tune_ev, test_ev)
    r = np.full(n, np.ceil(ycal.max() / (STEP * tr.mu))); e = ev_r(r, test); cands.append(('static_peak', '-', 0, None, e, e))
    for k in LEADS:
        for pol in ['reactive', 'oracle']:
            for h in HEAD_GRID:
                base = np.roll(y, k + 1) if pol == 'reactive' else y
                r = np.ceil(h * base / (STEP * tr.mu)); cands.append((pol, '-', k, h, ev_r(r, tune), ev_r(r, test)))
        for fp in sorted(glob.glob(f'{FC}/{nm}__*.npz')):
            mn = fp.split('__')[1][:-4]; q = np.load(fp)['q']
            if ONLY and not any(mn.startswith(x) for x in ONLY): continue
            if mn.startswith('ewma'):
                lev = q[:, :, 4]; sc = (q[:, :, 8] - q[:, :, 4]) / 1.6061  # recover MAD-based scale
                for c in [0, 0.5, 1, 1.5, 2, 3, 4, 6, 8]:
                    U = lev[:, k] + c * sc[:, k]; r = full(replicas_from_bounds(tr, U, k), k); cands.append((mn, 'ucb', k, c, ev_r(r, tune), ev_r(r, test)))
            for mode in MODES:
                grid = [0.95] if mode == 'slo_fixed95' else [t for t in TAU_GRID if not (mode == 'raw' and t > 0.9)]
                for tau in grid:
                    U = bounds_slo(tr, q, k, tau, 'slo_aci' if mode == 'slo_aci' else 'slo', ys) if mode.startswith('slo') else bounds_conformal(tr, q, k, tau, mode)
                    r = full(replicas_from_bounds(tr, U, k), k); cands.append((mn, mode, k, tau, ev_r(r, tune), ev_r(r, test)))
        print(nm, 'lead', k, 'done', flush=True)
    C = pd.DataFrame([dict(policy=p, mode=m, k=k, param=pa, tg=te['gpu_h'], tv=te['viol'], tn=te['nreq'], sg=se['gpu_h'], sv=se['viol'], sn=se['nreq'], p99=se['p99'])
                      for p, m, k, pa, te, se in cands])
    C.to_csv(f'results/cands_{nm}{TAG}.csv', index=False)
    rows = []
    for theta in THETAS:
        lam = theta * L_NOM / (0.01 * tr.req_per_h)
        C['tc'] = C.tg + lam * C.tv
        for (p, m, k), g in C.groupby(['policy', 'mode', 'k']):
            b = g.loc[g.tc.idxmin()]
            rows.append(dict(trace=nm, theta=theta, policy=p, mode=m, delay_min=5 * k, param=b.param, gpu_h=b.sg, viol_rate=b.sv / b.sn, p99_delay=b.p99, cost=b.sg + lam * b.sv))
    pd.DataFrame(rows).to_csv(f'results/policies_{nm}{TAG}.csv', index=False); print(nm, 'saved', flush=True)
