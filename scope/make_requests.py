# Per-request arrays (arrival second, context tokens, generated tokens) for request-level simulation.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import pandas as pd, numpy as np
BASE = {'code': pd.Timestamp('2024-05-10'), 'conv': pd.Timestamp('2024-05-12')}
for kind in ['code', 'conv']:
    parts = []
    for ch in pd.read_csv(f'raw_azure/az2024_{kind}.csv', chunksize=4_000_000):
        t = pd.to_datetime(ch.TIMESTAMP.str.slice(0, 26), format='%Y-%m-%d %H:%M:%S.%f', errors='coerce')
        t = t.fillna(pd.to_datetime(ch.TIMESTAMP.str.slice(0, 19), format='%Y-%m-%d %H:%M:%S'))
        parts.append(pd.DataFrame({'t': (t - BASE[kind]).dt.total_seconds().astype('float64'), 'ctx': ch.ContextTokens.astype('int32'), 'gen': ch.GeneratedTokens.astype('int32')}))
    d = pd.concat(parts).sort_values('t'); d = d[(d.t >= 0) & (d.t < 7 * 86400)]
    np.savez_compressed(f'sim/req_Z_{kind}.npz', t=d.t.values, ctx=d.ctx.values, gen=d.gen.values); print(kind, len(d))
cols = ['Timestamp', 'Request tokens', 'Response tokens']
for seg, files in {'A': ['BurstGPT_1.csv', 'BurstGPT_2.csv'], 'B': ['BurstGPT_3.csv']}.items():
    d = pd.concat([pd.read_csv('raw/' + f, usecols=cols) for f in files]).sort_values('Timestamp')
    t0 = d.Timestamp.min(); t0 = t0 - t0 % 3600
    np.savez_compressed(f'sim/req_{seg}_all.npz', t=(d.Timestamp - t0).values.astype('float64'), ctx=d['Request tokens'].values.astype('int32'), gen=d['Response tokens'].values.astype('int32')); print(seg, len(d))
