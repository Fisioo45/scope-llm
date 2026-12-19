import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from scipy import stats
rows = []
for fp in sorted(glob.glob('results/fc_tuned/*.npz')):
    uid, ms = os.path.basename(fp)[:-4].split('__'); mn, sd = ms.rsplit('-s', 1); fr = uid.split('_')[-1]
    z = np.load(fp); y = series(uid); o = z['orig']; te = is_test(len(y), fr, o)
    r = metrics(y, o[te], SPEC[fr]['H'], SPEC[fr]['m'], z['q'][te]); r.update(uid=uid, freq=fr, model=mn + '-tuned', seed=int(sd)); rows.append(r)
T = pd.DataFrame(rows); T.to_csv('results/metrics_tuned_seeds.csv', index=False)
sd = T.groupby(['model', 'freq']).apply(lambda g: g.groupby('seed').WQL.mean().std()).unstack(); print('across-seed SD of mean WQL:'); print(sd.round(4).to_string())
Tm = T.groupby(['uid', 'freq', 'model'], as_index=False)[['MASE', 'WAPE', 'WQL', 'cov80', 'MSIS80']].mean()
M = pd.read_csv('results/metrics_all.csv')
A = pd.concat([M[['uid', 'freq', 'model', 'MASE', 'WAPE', 'WQL', 'cov80', 'MSIS80']], Tm]); A.to_csv('results/metrics_with_tuned.csv', index=False)
piv = A.pivot_table(index='uid', columns='model', values='WQL').dropna(axis=1)
rel = np.exp(np.log(piv.div(piv['snaive'], axis=0)).groupby(piv.index.str.split('_').str[-1]).mean())
print(rel.T.round(3).sort_values('1h').to_string())
rk = piv.rank(axis=1).mean().sort_values(); print(rk.round(2).to_string())
k, N = piv.shape[1], piv.shape[0]; CD = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * N)); print('CD', round(CD, 2), k, N)
cov = A.pivot_table(index='model', columns='freq', values='cov80'); print(cov.round(3).to_string())
