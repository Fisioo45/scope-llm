import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np, pandas as pd, glob
t, ctx, gen = [], [], []
for f in sorted(glob.glob('raw_ghcp/calls_d*.npz')):
    z = np.load(f); t.append(z['t']); ctx.append(np.maximum(z['prompt'] - z['cached'], 0)); gen.append(z['completion'])
t = np.concatenate(t); ctx = np.concatenate(ctx).astype('int64'); gen = np.concatenate(gen).astype('int64')
o = np.argsort(t, kind='stable'); t, ctx, gen = t[o], ctx[o], gen[o]; keep = (t >= 0) & (t < 7 * 86400); t, ctx, gen = t[keep], ctx[keep], gen[keep]
np.savez_compressed('sim/req_G_all.npz', t=t, ctx=ctx, gen=gen); print('calls', len(t), 'uncached prompt mean', ctx.mean(), 'completion mean', gen.mean())
out = []
for fr, s in [('5min', 300), ('15min', 900)]:
    nb = 7 * 86400 // s; b = (t // s).astype(int)
    for tgt, v in [('req', np.bincount(b, minlength=nb)[:nb]), ('tok', np.bincount(b, weights=ctx + gen, minlength=nb)[:nb])]:
        out.append(pd.DataFrame({'unique_id': f'G_all_{tgt}_{fr}', 'seg': 'G', 'grp': 'all', 'target': tgt, 'freq': fr,
                                 'ds': pd.Timestamp('2026-06-01') + pd.to_timedelta(np.arange(nb) * s, unit='s'), 'y': v.astype(float)}))
S = pd.concat(out); S.to_pickle('series/ghcp_series.pkl'); print(S.groupby('unique_id').y.agg(['size', 'mean', 'min', 'max']).round(0).to_string())
print('daily calls', [int(((t >= d * 86400) & (t < (d + 1) * 86400)).sum()) for d in range(7)])
