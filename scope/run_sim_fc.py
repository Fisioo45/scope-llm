import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(paths.THREADS)
from lib import *
from sim_series import *
import lib; lib.FIT_ONCE.update({'autoets'})
OUT = FC_SIM; os.makedirs(OUT, exist_ok=True)
names = sys.argv[1].split(','); models = sys.argv[2].split(',')
for nm in names:
    y = work_series(nm); o, te0, cal0 = sim_origins(nm, len(y)); H = H_SIM; m = 288
    for mn in models:
        fp = f'{OUT}/{nm}__{mn}.npz'
        if os.path.exists(fp): continue
        t0 = time.time()
        if mn in ('naive', 'snaive', 'autoets', 'autotheta', 'autoarima', 'mstl'):
            q = sf_forecast(mn, y, o, H, m)
        else:
            q = fm_forecast(mn, contexts(y, o, L=2048), H, bs=64)
        np.savez_compressed(fp, q=q.astype('float32'), orig=o, te0=te0, cal0=cal0, sec=time.time() - t0)
        print(nm, mn, f'{time.time()-t0:.0f}s', flush=True)
