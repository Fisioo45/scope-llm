import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import pandas as pd, numpy as np
BASE = {'code': pd.Timestamp('2024-05-10'), 'conv': pd.Timestamp('2024-05-12')}
out = []
for kind in ['code', 'conv']:
    acc = {}
    for ch in pd.read_csv(f'raw_azure/az2024_{kind}.csv', chunksize=4_000_000):
        t = pd.to_datetime(ch.TIMESTAMP.str.slice(0, 19), format='%Y-%m-%d %H:%M:%S')
        sec = ((t - BASE[kind]).dt.total_seconds()).to_numpy()
        tok = (ch.ContextTokens + ch.GeneratedTokens).to_numpy()
        for fr, s in [('5min', 300), ('15min', 900)]:
            b = (sec // s).astype(int); nb = int(7 * 86400 // s) + 1
            r = np.bincount(b, minlength=nb)[:nb]; w = np.bincount(b, weights=tok, minlength=nb)[:nb]
            a = acc.setdefault(fr, [np.zeros(nb), np.zeros(nb)]); a[0] += r; a[1] += w
    for fr, (r, w) in acc.items():
        n = int(7 * 86400 // {'5min': 300, '15min': 900}[fr])
        for tgt, v in [('req', r[:n]), ('tok', w[:n])]:
            out.append(pd.DataFrame({'unique_id': f'Z_{kind}_{tgt}_{fr}', 'seg': 'Z', 'grp': kind, 'target': tgt, 'freq': fr,
                                     'ds': BASE[kind] + pd.to_timedelta(np.arange(n) * {'5min': 300, '15min': 900}[fr], unit='s'), 'y': v}))
s = pd.concat(out, ignore_index=True); s.to_pickle('series/azure_series.pkl')
print(s.groupby('unique_id').y.agg(['size', 'mean', 'min', 'max']).round(1).to_string())
