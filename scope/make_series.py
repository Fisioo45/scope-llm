# BurstGPT -> regular time series. Segment A = files 1+2 (days 0-121), B = file 3 (days 225-335).
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import pandas as pd, numpy as np
cols = ['Timestamp', 'Model', 'Request tokens', 'Response tokens', 'Total tokens', 'Log Type']
segs = {'A': ['BurstGPT_1.csv', 'BurstGPT_2.csv'], 'B': ['BurstGPT_3.csv']}
out = []
for seg, files in segs.items():
    d = pd.concat([pd.read_csv('raw/' + f, usecols=cols) for f in files], ignore_index=True)
    t0 = d.Timestamp.min(); t0 = t0 - t0 % 3600  # align to hour
    d['grp'] = d.Model.str.replace('ChatGPT', 'GPT35').str.replace('-', '') + '_' + np.where(d['Log Type'].str.startswith('Conv'), 'conv', 'api')
    end = d.Timestamp.max()
    for freq, sec in [('5min', 300), ('15min', 900), ('1h', 3600)]:
        nb = int((end - t0) // sec) + 1
        b = ((d.Timestamp - t0) // sec).astype(int)
        for name, mask in [('all', slice(None))] + [(g, d.grp == g) for g in sorted(d.grp.unique())]:
            sub_b = b[mask]; sub = d[mask]
            req = np.bincount(sub_b, minlength=nb)
            tok = np.bincount(sub_b, weights=sub['Total tokens'], minlength=nb)
            for tgt, v in [('req', req), ('tok', tok)]:
                out.append(pd.DataFrame({'unique_id': f'{seg}_{name}_{tgt}_{freq}', 'seg': seg, 'grp': name, 'target': tgt, 'freq': freq,
                                         'ds': pd.Timestamp('2023-01-01') + pd.to_timedelta(np.arange(nb) * sec, unit='s'), 'y': v.astype('float64')}))
s = pd.concat(out, ignore_index=True)
s.to_pickle('series/burstgpt_series.pkl')
summ = s.groupby('unique_id').agg(n=('y', 'size'), mean=('y', 'mean'), zero_share=('y', lambda v: (v == 0).mean()), p95=('y', lambda v: v.quantile(.95)), mx=('y', 'max'))
pd.set_option('display.width', 200); print(summ[summ.index.str.contains('_req_')].round(2).to_string())
