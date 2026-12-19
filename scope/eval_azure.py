import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from run_azure import AZ, SP, az_test
from conformal_sim import upper_bounds
rows, par = [], []
for fp in sorted(glob.glob('results/fc_az/*.npz')):
    uid, mn = os.path.basename(fp)[:-4].split('__'); fr = uid.split('_')[-1]; H, m = SP[fr]['H'], SP[fr]['m']
    z = np.load(fp); y = AZ.loc[AZ.unique_id == uid, 'y'].to_numpy(); o = z['orig']; q = z['q']; te = az_test(len(y), fr, o); cal = ~te
    r = metrics(y, o[te], H, m, q[te]); Y = np.stack([y[i:i + H] for i in o])
    sig = np.maximum(q[..., 8] - q[..., 0], 1e-3 * (np.abs(Y[cal]).mean() + 1))
    for a in [0.05, 0.10]:
        for meth in ['raw', 'split', 'aci']:
            U = np.maximum(upper_bounds(Y, q[..., 8], cal, a, meth, sig), 0); r[f'cov_{meth}_{a}'] = np.mean(Y[te] <= U[te])
    rows.append(dict(uid=uid, model=mn, freq=fr, **r))
    if '_tok_' in uid:
        C = np.median(Y[cal]) / 2; gpk = np.sum(np.ceil(np.full_like(Y[te], Y[cal].max()) / C))
        for a in [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]:
            U = np.maximum(upper_bounds(Y, q[..., 8], cal, a, 'split', sig), 0); rr = np.ceil(U[te] / C)
            par.append(dict(uid=uid, model=mn, alpha=a, viol=np.mean(Y[te] > rr * C), gpu=rr.sum() / gpk))
R = pd.DataFrame(rows); R.to_csv('results/azure_metrics.csv', index=False)
for ds, Rd in [('Azure', R[R.uid.str.startswith('Z_')]), ('Copilot', R[R.uid.str.startswith('G_')]), ('AzureLMM', R[R.uid.str.startswith('L_')])]:
    p = Rd.pivot_table(index='uid', columns='model', values='WQL'); print(ds, 'WQL rel snaive'); print(np.exp(np.log(p.div(p['snaive'], axis=0)).mean()).sort_values().round(3).to_string())
piv = R.pivot_table(index='uid', columns='model', values='WQL')
rel = np.exp(np.log(piv.div(piv['snaive'], axis=0)).mean()).sort_values(); print('WQL rel. to snaive (geo mean, 8 series):'); print(rel.round(3).to_string())
print('mean rank:'); print(piv.rank(axis=1).mean().sort_values().round(2).to_string())
FM = ['chronos-2', 'chronos-bolt-base', 'chronos-bolt-small', 'timesfm-2.5', 'tirex', 'moirai-2.0-small']
print('coverage (FM mean):'); print(R[R.model.isin(FM)][[c for c in R.columns if c.startswith('cov')]].mean().round(3).to_string())
P = pd.DataFrame(par); P.to_csv('results/azure_pareto.csv', index=False)
out = {}
for (u, mn), g in P.groupby(['uid', 'model']):
    g = g.sort_values('viol'); out[(u, mn)] = np.interp(0.05, g.viol, g.gpu) if g.viol.min() <= 0.05 <= g.viol.max() else np.nan
s = pd.Series(out).unstack(); print('GPU at 5% violation (static peak = 1):'); print(s.mean().sort_values().round(3).to_string()); print(s.count().min())
