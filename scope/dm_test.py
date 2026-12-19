# Diebold-Mariano (HLN-corrected) on per-origin mean quantile loss; origins are non-overlapping so lag h=1.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from scipy import stats
FM = ['chronos-2', 'chronos-bolt-base', 'chronos-bolt-small', 'chronos-bolt-tiny', 'timesfm-2.5', 'tirex', 'moirai-2.0-small']
def qloss(Y, q):  # per-origin mean pinball loss, scaled by series mean
    return np.mean([np.maximum(a * (Y - q[..., i]), (a - 1) * (Y - q[..., i])) for i, a in enumerate(QL)], axis=(0, 2))
def dm(d):
    T = len(d); s = d.std(ddof=1)
    if s == 0: return 0.0, 1.0
    t = d.mean() / (s / np.sqrt(T)) * np.sqrt((T - 1) / T)  # HLN correction with h=1
    return t, 2 * stats.t.sf(abs(t), T - 1)
M = pd.read_csv('results/metrics_all.csv')
rows = []
for uid, g in M.groupby('uid'):
    fr = uid.split('_')[-1]; y = series(uid); H = SPEC[fr]['H']
    base = g[~g.model.isin(FM)].sort_values('WQL').iloc[0].model
    def L(mn):
        z = np.load(f'results/fc/{uid}__{mn}.npz'); o = z['orig']; te = is_test(len(y), fr, o)
        Y = np.stack([y[i:i + H] for i in o[te]]); return qloss(Y, z['q'][te])
    Lb = L(base)
    for f in FM:
        t, p = dm(L(f) - Lb)
        rows.append(dict(uid=uid, freq=fr, fm=f, best_baseline=base, t=t, p=p, fm_better=t < 0))
R = pd.DataFrame(rows); R.to_csv('results/dm_tests.csv', index=False)
R['sig_better'] = (R.p < 0.05) & R.fm_better; R['sig_worse'] = (R.p < 0.05) & ~R.fm_better
print(R.groupby('fm')[['fm_better', 'sig_better', 'sig_worse']].sum().sort_values('sig_better', ascending=False).to_string())
print('\nbest baseline counts:', R.drop_duplicates('uid').best_baseline.value_counts().to_dict())
print(R[R.fm == 'chronos-2'].groupby('freq')[['sig_better', 'sig_worse']].sum())
