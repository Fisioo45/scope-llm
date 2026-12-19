import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
FMS = ['chronos-bolt-tiny', 'chronos-bolt-small', 'chronos-bolt-base', 'chronos-2', 'timesfm-2.5', 'tirex', 'moirai-2.0-small']
STATS = ['naive', 'snaive', 'autoets', 'autotheta', 'mstl', 'autoarima']
GRPS = ['all_req', 'all_tok', 'GPT35_conv_req', 'GPT4_conv_req', 'GPT35_api_req', 'GPT4_api_req']
freqs = sys.argv[1].split(','); models = sys.argv[2].split(',') if len(sys.argv) > 2 else FMS + STATS
os.makedirs('results/fc', exist_ok=True)
for fr in freqs:
    for seg in ['A', 'B']:
        for g in GRPS:
            uid = f'{seg}_{g}_{fr}'; y = series(uid); sp = SPEC[fr]; orig = origins(len(y), fr)
            for mn in models:
                fp = f'results/fc/{uid}__{mn}.npz'
                if os.path.exists(fp): continue
                t0 = time.time()
                try:
                    q = sf_forecast(mn, y, orig, sp['H'], sp['m']) if mn in STATS else fm_forecast(mn, contexts(y, orig), sp['H'])
                except Exception as e:
                    print('FAIL', uid, mn, repr(e)[:200], flush=True); continue
                np.savez_compressed(fp, q=q.astype('float32'), orig=orig, sec=time.time() - t0)
                print(f'{uid} {mn} {time.time()-t0:.1f}s', flush=True)
