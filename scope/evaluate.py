import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from scipy import stats
rows = []
for fp in sorted(glob.glob('results/fc/*.npz')):
    uid, mn = os.path.basename(fp)[:-4].split('__'); seg, *_, fr = uid.split('_')
    z = np.load(fp); y = series(uid); orig = z['orig']; te = is_test(len(y), fr, orig)
    r = metrics(y, orig[te], SPEC[fr]['H'], SPEC[fr]['m'], z['q'][te])
    r.update(uid=uid, seg=seg, freq=fr, grp=uid[2:].rsplit('_', 1)[0], model=mn, sec=float(z['sec'])); rows.append(r)
R = pd.DataFrame(rows); R.to_csv('results/metrics_all.csv', index=False)
# relative to seasonal naive, geometric mean over series
for met in ['MASE', 'WQL']:
    piv = R.pivot_table(index='uid', columns='model', values=met)
    full = piv.dropna(axis=1, thresh=int(0.9 * len(piv)))
    print(f'\n== {met}: geometric mean relative to snaive (n_series={len(piv)})')
    rel = np.exp(np.log(full.div(full['snaive'], axis=0)).groupby(piv.index.str.split('_').str[-1]).mean())
    print(rel.T.round(3).sort_values('1h').to_string())
piv = R.pivot_table(index='uid', columns='model', values='WQL').dropna(axis=1)
rk = piv.rank(axis=1).mean().sort_values(); print('\nmean rank WQL (all series):'); print(rk.round(2).to_string())
print('Friedman', stats.friedmanchisquare(*[piv[c] for c in piv.columns]))
cov = R.pivot_table(index='freq', columns='model', values='cov80'); print('\ncov80 mean by freq:'); print(cov.T.round(3).to_string())
# Nemenyi critical difference on WQL ranks (all series with all models)
k, N = piv.shape[1], piv.shape[0]
qa = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)
CD = qa * np.sqrt(k * (k + 1) / (6 * N)); print(f'Nemenyi CD (alpha=0.05, k={k}, N={N}): {CD:.2f}')
rk.to_csv('results/ranks_wql.csv'); open('results/cd.txt', 'w').write(f'{CD:.4f},{k},{N}')
