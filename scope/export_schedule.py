"""Export a replay package for the GPU validation: the requests of a test window and the per-interval replica schedules of
selected policies (rebuilt from the settings chosen in run_policies2). Usage:
  python export_schedule.py Z_code --theta 1 --lead 15 --start-h 6 --hours 1
Writes results/replay_<trace>_L<lead>_s<start>.npz"""
import os, sys, argparse; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np
import pandas as pd
from sim_series import FC_SIM
from sim_core import Trace, ystar, bounds_slo, replicas_from_bounds, STEP, L_NOM
from sim_series import load_req
ap = argparse.ArgumentParser(); ap.add_argument('trace'); ap.add_argument('--theta', type=float, default=1.0); ap.add_argument('--lead', type=int, default=15)
ap.add_argument('--start-h', type=float, default=6.0); ap.add_argument('--hours', type=float, default=1.0); ap.add_argument('--matched', action='store_true', help='also export schedules matched to random load balancing'); a = ap.parse_args()
tr = Trace(a.trace); ys = ystar(tr); n = len(tr.y); o = tr.o; k = a.lead // 5
P = pd.read_csv(f'results/policies2_{a.trace}.csv'); P = P[(P.theta == a.theta) & (P.delay_min == a.lead)]
def param(pol, mode): return P[(P.policy == pol) & (P['mode'] == mode)].param.iloc[0]
def full(vals): r = np.full(n, np.nan); r[o + k] = vals; return r
sched = {}
sched['reactive'] = np.ceil(float(param('reactive', '-')) * np.roll(tr.y, k + 1) / (STEP * tr.mu))
sched['static_peak'] = np.full(n, np.ceil(tr.y[tr.cal0:tr.te0].max() / (STEP * tr.mu)))
q = np.load(f'{FC_SIM}/{a.trace}__chronos-2.npz')['q']
sched['scope_chronos2'] = full(replicas_from_bounds(tr, bounds_slo(tr, q, k, 0.95, 'slo', ys), k))
qe = np.load(f'{FC_SIM}/{a.trace}__ewma-0.5.npz')['q']; c = float(param('ewma-0.5', 'ucb'))
sched['ewma_ucb'] = full(np.ceil(np.maximum(qe[:, k, 4] + c * (qe[:, k, 8] - qe[:, k, 4]) / 1.6061, 0) / (STEP * tr.mu)))
# Dispatch-matched schedules: SCOPE calibrated to the replica count required under random load balancing (the dispatch model
# of the single-replica replay), and the reactive margin tuned under the same dispatch (run_policies2.py with SCOPE_DISPATCH=rlb).
fr = f'results/policies2_{a.trace}_rlb.csv'
if a.matched:
    from sim_rlb import TraceRLB, ystar_rlb
    trr = TraceRLB(a.trace); ysr = ystar_rlb(trr, ys)
    sched['scope_matched'] = full(replicas_from_bounds(tr, bounds_slo(tr, q, k, 0.95, 'slo', ysr), k))
    R = pd.read_csv(fr); h = float(R[(R.theta == a.theta) & (R.delay_min == a.lead) & (R.policy == 'reactive')].param.iloc[0])
    sched['reactive_matched'] = np.ceil(h * np.roll(tr.y, k + 1) / (STEP * tr.mu))
j0 = tr.te0 + int(a.start_h * 3600 // STEP); j1 = j0 + int(a.hours * 3600 // STEP)
t, ctx, gen = load_req(a.trace); m = (t >= j0 * STEP) & (t < j1 * STEP)
cal = (t >= tr.cal0 * STEP) & (t < tr.te0 * STEP); dur = (tr.te0 - tr.cal0) * STEP
out = f'results/replay_{a.trace}_L{a.lead}_s{a.start_h:g}{"_matched" if a.matched else ""}.npz'
np.savez_compressed(out, t=t[m] - j0 * STEP, ctx=ctx[m], gen=gen[m], j0=j0, step=STEP, l_nom=L_NOM,
                    cal_ctx_rate=ctx[cal].sum() / dur, cal_gen_rate=gen[cal].sum() / dur,
                    **{f'r_{p}': np.maximum(np.nan_to_num(v[j0:j1], nan=1), 1) for p, v in sched.items()})
print(out, 'requests', int(m.sum()), {p: v[j0:j1].astype(int).tolist()[:6] for p, v in sched.items()})
