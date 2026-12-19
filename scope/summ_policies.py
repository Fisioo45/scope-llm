import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import pandas as pd, numpy as np, glob
pd.set_option('display.width', 250)
D = pd.concat([pd.read_csv(f) for f in glob.glob('results/policies_*.csv')], ignore_index=True)
D['key'] = D['policy'] + '|' + D['mode']
FM = ['chronos-2', 'chronos-bolt-small', 'moirai-2.0-small', 'tirex']
rows = []
for (tr, th, lead), g in D.groupby(['trace', 'theta', 'delay_min']):
    st = D[(D.trace == tr) & (D.theta == th) & (D.policy == 'static_peak')]
    ref = g[g.policy == 'reactive'].iloc[0]
    def pick(models, mode):
        x = g[g.policy.isin(models) & (g['mode'] == mode)]
        return x.loc[x.cost.idxmin()] if len(x) else None
    for lab, models, mode in [('SCOPE (TSFM, τ=0.95)', ['chronos-2'], 'slo_fixed95'), ('SCOPE (TSFM, cost-tuned τ)', ['chronos-2'], 'slo'), ('SCOPE (TSFM, ACI)', ['chronos-2'], 'slo_aci'),
                              ('AutoETS + SLO conformal (τ=0.95)', ['autoets'], 'slo_fixed95'), ('Seasonal Naive + SLO conformal (τ=0.95)', ['snaive'], 'slo_fixed95'),
                              ('TSFM + work conformal (round 1)', ['chronos-2'], 'split_static'), ('TSFM raw quantile', ['chronos-2'], 'raw'),
                              ('Reactive (tuned headroom)', ['reactive'], '-'), ('Interval oracle (tuned headroom)', ['oracle'], '-')]:
        r = pick(models, mode)
        if r is None: continue
        rows.append(dict(trace=tr, theta=th, lead=lead, policy=lab, cost_vs_reactive=r.cost / ref.cost, viol_pct=100 * r.viol_rate, gpu_vs_reactive=r.gpu_h / ref.gpu_h))
S = pd.DataFrame(rows); S.to_csv('results/policy_summary.csv', index=False)
x = S[S.theta == 1.0]
print(x.pivot_table(index='policy', columns=['trace', 'lead'], values='cost_vs_reactive').round(2).to_string())
print(x.pivot_table(index='policy', columns=['trace', 'lead'], values='viol_pct').round(2).to_string())
print('theta sensitivity (SCOPE tau=.95 cost vs reactive, mean over leads):')
print(S[S.policy.str.startswith('SCOPE (TSFM, τ=0.95)')].pivot_table(index='trace', columns='theta', values='cost_vs_reactive').round(3).to_string())
print(S[S.policy.str.startswith('SCOPE (TSFM, cost')].pivot_table(index='trace', columns='theta', values='cost_vs_reactive').round(3).to_string())
