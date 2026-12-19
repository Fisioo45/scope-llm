# EWMA forecaster with EWMA absolute-residual scale (UCB-style baseline from predictive LLM autoscaling literature).
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim_series import work_series, sim_origins, H_SIM, FC_SIM
from scipy.stats import norm
Z = norm.ppf(np.round(np.arange(0.1, 1.0, 0.1), 1)) * 1.2533   # mean abs dev -> std
for nm in (sys.argv[1].split(',') if len(sys.argv) > 1 else ['Z_code', 'Z_conv', 'G_all', 'L_mm']):
    y = work_series(nm); o, te0, cal0 = sim_origins(nm, len(y))
    for a in [0.2, 0.5, 0.8]:
        lev = np.zeros(len(y)); mad = np.zeros(len(y)); l = y[0]; m = 0.0
        for t in range(len(y)):          # lev[t], mad[t]: state after observing y[t]
            e = y[t] - l; m = a * abs(e) + (1 - a) * m; l = a * y[t] + (1 - a) * l; lev[t] = l; mad[t] = m
        L = lev[o - 1]; S = mad[o - 1]
        q = np.maximum(L[:, None, None] + S[:, None, None] * Z[None, None, :] * np.ones((1, H_SIM, 1)), 0)
        np.savez_compressed(f'{FC_SIM}/{nm}__ewma-{a}.npz', q=q.astype('float32'), orig=o, te0=te0, cal0=cal0, sec=0.0)
    print(nm, 'ok')
