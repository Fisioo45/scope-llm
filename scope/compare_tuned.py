"""Like-for-like comparison of SCOPE and the reactive policy under per-replica queues (default: power of two choices, JSQ(2)).
Both policies have one setting (tau, headroom h). It is chosen on the calibration day only, by two rules:
  cost: lowest cost at theta = 1;   slo: fewest GPU-hours with <= 1% of requests waiting > T_q.
Reported on the test days: SCOPE / reactive ratio with 6-h block-bootstrap 95% intervals, and violation rates.
Usage: python compare_tuned.py            (all four traces, writes results/tuned_jsq2.csv)
       python compare_tuned.py rlb        (same under random load balancing, writes results/tuned_rlb.csv)"""
import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); TR = [('Z_code', '10'), ('Z_conv', '10'), ('G_all', '10'), ('L_mm', '1')]
if len(sys.argv) == 1 or sys.argv[1] in ('jsq2', 'rlb'):
    disp = sys.argv[1] if len(sys.argv) > 1 else 'jsq2'
    for nm, l in TR:
        subprocess.run([sys.executable, os.path.abspath(__file__), nm], check=True, env=dict(os.environ, SCOPE_DISPATCH=disp, SCOPE_LNOM=l))
    import pandas as pd
    res = os.path.join(os.path.dirname(HERE), 'results'); D = pd.concat([pd.read_csv(f'{res}/tuned_{disp}_{nm}.csv') for nm, _ in TR])
    D.sort_values(['rule'], kind='stable').to_csv(f'{res}/tuned_{disp}.csv', index=False); print(D.sort_values(['rule'], kind='stable').to_string(index=False)); raise SystemExit
sys.path.insert(0, HERE); import paths  # noqa: E402,F401
import numpy as np, pandas as pd  # noqa: E402
from sim_core import ystar, bounds_slo, replicas_from_bounds, STEP, TAU_GRID, L_NOM, T_Q  # noqa: E402
from sim_rlb import TraceRLB, ystar_rlb, evaluate_full_rlb  # noqa: E402
from sim_series import FC_SIM  # noqa: E402
TAUS = np.concatenate([[0.05, 0.1, 0.2, 0.3, 0.4], TAU_GRID]); HEAD = np.array([1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 12, 14])
nm = sys.argv[1]; rng = np.random.default_rng(0); tr = TraceRLB(nm); n, o = len(tr.y), tr.o; ys = ystar_rlb(tr, ystar(tr)); q = np.load(f'{FC_SIM}/{nm}__chronos-2.npz')['q']
tune, test = (tr.cal0 + 12, tr.te0), (tr.te0 + 12, n - 11); lam = L_NOM / (0.01 * tr.req_per_h); out = []
def ci(a, b, B=2000, L=6):
    H = len(a); st = rng.integers(0, H - L + 1, (B, int(np.ceil(H / L)))); i = (st[..., None] + np.arange(L)).reshape(B, -1)[:, :H]
    return np.percentile(b[i].sum(1) / a[i].sum(1), [2.5, 97.5])
for k in (0, 3, 11):
    pol = {'scope': [], 'reactive': []}
    for g in TAUS:
        r = np.full(n, np.nan); r[o + k] = replicas_from_bounds(tr, bounds_slo(tr, q, k, g, 'slo', ys), k); pol['scope'].append((g, r))
    for h in HEAD: pol['reactive'].append((h, np.ceil(h * np.roll(tr.y, k + 1) / (STEP * tr.mu))))
    ev = {p: [(g, evaluate_full_rlb(tr, r, *tune, 5 * k, T_Q), evaluate_full_rlb(tr, r, *test, 5 * k, T_Q)) for g, r in v] for p, v in pol.items()}
    for rule in ('cost', 'slo'):
        sel = {}
        for p, v in ev.items():
            c = [e['gpu_h'] + lam * e['viol'] if rule == 'cost' else (e['gpu_h'] if e['viol'] / e['nreq'] <= 0.01 else np.inf) for _, e, _ in v]
            sel[p] = v[int(np.argmin(c))] if np.isfinite(min(c)) else None
        if None in sel.values():  # no setting of at least one policy keeps violations <= 1% on the calibration day; report the lowest rate reached
            out.append(dict(trace=nm, lead_min=5 * k, rule=rule, **{f'{p}_lowest_cal_viol_pct': round(100 * min(e['viol'] / e['nreq'] for _, e, _ in v), 2) for p, v in ev.items()})); continue
        w = lam if rule == 'cost' else 0.0; s, r = sel['scope'], sel['reactive']; f = lambda e: e['hg'] + w * e['hv']; tot = lambda e: e['gpu_h'] + w * e['viol']
        lo, hi = ci(f(r[2]), f(s[2]))
        out.append(dict(trace=nm, lead_min=5 * k, rule=rule, tau=s[0], headroom=r[0], ratio=round(tot(s[2]) / tot(r[2]), 3), ci_lo=round(lo, 3), ci_hi=round(hi, 3),
                        scope_viol_pct=round(100 * s[2]['viol'] / s[2]['nreq'], 2), reactive_viol_pct=round(100 * r[2]['viol'] / r[2]['nreq'], 2), scope_gpu_h=round(s[2]['gpu_h']), reactive_gpu_h=round(r[2]['gpu_h'])))
pd.DataFrame(out).to_csv(f'results/tuned_{os.environ["SCOPE_DISPATCH"]}_{nm}.csv', index=False); print(nm, 'done', flush=True)
