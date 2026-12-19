"""Azure LMM (multimodal) inference trace 2025 release: 1 week, Oct 15 12:00 - Oct 22 12:00 2024 (UTC)."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np, pandas as pd
BASE = pd.Timestamp('2024-10-15 12:00:00', tz='UTC')
d = pd.read_csv('raw_lmm/lmm.csv.gz'); t = (pd.to_datetime(d.TIMESTAMP, format='ISO8601') - BASE).dt.total_seconds().to_numpy()
o = np.argsort(t, kind='stable'); t = t[o]; ctx = d.ContextTokens.to_numpy()[o].astype('int64'); gen = d.GeneratedTokens.to_numpy()[o].astype('int64')
keep = (t >= 0) & (t < 7 * 86400); t, ctx, gen = t[keep], ctx[keep], gen[keep]
np.savez_compressed('sim/req_L_mm.npz', t=t, ctx=ctx, gen=gen)
out = []
for fr, s in [('5min', 300), ('15min', 900)]:
    nb = 7 * 86400 // s; b = (t // s).astype(int)
    for tgt, v in [('req', np.bincount(b, minlength=nb)[:nb]), ('tok', np.bincount(b, weights=ctx + gen, minlength=nb)[:nb])]:
        out.append(pd.DataFrame({'unique_id': f'L_mm_{tgt}_{fr}', 'seg': 'L', 'grp': 'mm', 'target': tgt, 'freq': fr,
                                 'ds': pd.Timestamp('2024-10-15 12:00') + pd.to_timedelta(np.arange(nb) * s, unit='s'), 'y': v.astype(float)}))
S = pd.concat(out); S.to_pickle('series/lmm_series.pkl'); print(S.groupby('unique_id').y.agg(['size', 'mean', 'min', 'max']).round(0).to_string())
