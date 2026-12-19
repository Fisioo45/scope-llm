# Context-length ablation for foundation models (1h and 15min, all 24 series).
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(paths.THREADS)
from lib import *
GRPS = ['all_req', 'all_tok', 'GPT35_conv_req', 'GPT4_conv_req', 'GPT35_api_req', 'GPT4_api_req']
OUT = 'results/fc_ctx'; os.makedirs(OUT, exist_ok=True)
for L in [256, 512]:
    for fr in (['1h', '15min'] if L == 256 else ['1h']):
        for seg in 'AB':
            for g in GRPS:
                u = f'{seg}_{g}_{fr}'; y = series(u); o = origins(len(y), fr)
                for mn in ['chronos-2', 'chronos-bolt-small', 'tirex', 'moirai-2.0-small']:
                    fp = f'{OUT}/{u}__{mn}__L{L}.npz'
                    if os.path.exists(fp): continue
                    q = fm_forecast(mn, contexts(y, o, L=L), SPEC[fr]['H']); np.savez_compressed(fp, q=q.astype('float32'), orig=o)
        print('ctx', L, 'done', flush=True)
