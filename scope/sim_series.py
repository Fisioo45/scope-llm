# 5-min "work" series for request-level simulation: w_i = ctx_i + R*gen_i (prefill-equivalent tokens; decode R=5x costlier per token).
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np, pandas as pd
R_DEC = float(os.environ.get('SCOPE_RDEC', '5'))
FC_SIM = os.environ.get('SCOPE_FCSIM', 'results/fc_sim')
WIN = {'Z_code': dict(test_days=3, cal_days=1, warm_days=1), 'Z_conv': dict(test_days=3, cal_days=1, warm_days=1), 'A_all': dict(test_days=14, cal_days=7, warm_days=7), 'B_all': dict(test_days=14, cal_days=7, warm_days=7), 'G_all': dict(test_days=3, cal_days=1, warm_days=1), 'L_mm': dict(test_days=3, cal_days=1, warm_days=1)}
H_SIM = 12
def load_req(name):
    z = np.load(f'sim/req_{name}.npz'); return z['t'], z['ctx'].astype('float64'), z['gen'].astype('float64')
def work_series(name, step=300):
    t, c, g = load_req(name); w = c + R_DEC * g
    nb = int(t.max() // step) + 1; return np.bincount((t // step).astype(int), weights=w, minlength=nb)
def sim_origins(name, n, step=300):
    per_day = 86400 // step; wnd = WIN[name]
    start = n - (wnd['test_days'] + wnd['cal_days'] + wnd['warm_days']) * per_day
    cal0 = n - (wnd['test_days'] + wnd['cal_days']) * per_day
    return np.arange(start, n - H_SIM + 1), n - wnd['test_days'] * per_day, cal0   # origins every 5 min; test start; calibration start
