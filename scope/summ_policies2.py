"""Summary of round-3 policies: cost relative to tuned reactive, with moving-block bootstrap 95% CIs (6-hour blocks)."""
import os, sys, glob; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np, pandas as pd
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
SHOW = [('SCOPE (Chronos-2, τ=0.95)', 'chronos-2', 'slo_fixed95'), ('SCOPE, pooled target under RLB (Chronos-2)', 'chronos-2', 'slo_pooledtarget95'), ('SCOPE-M level (Chronos-2, τ=0.95)', 'chronos-2', 'slo_mlevel95'),
        ('SCOPE-M hour (Chronos-2, τ=0.95)', 'chronos-2', 'slo_mhour95'), ('SCOPE best TSFM (τ=0.95)', 'TSFM', 'slo_fixed95'),
        ('SCOPE cost-tuned τ (Chronos-2)', 'chronos-2', 'slo'), ('SCOPE + ACI (Chronos-2)', 'chronos-2', 'slo_aci'),
        ('EWMA + SLO calibration (τ=0.95)', 'EWMA', 'slo_fixed95'), ('EWMA + UCB margin', 'EWMA', 'ucb'), ('AutoETS + SLO calibration (τ=0.95)', 'autoets', 'slo_fixed95'),
        ('BACC (Chronos-2)', 'chronos-2', 'bacc'), ('BACC (EWMA)', 'ewma-0.5', 'bacc'), ('Poisson queueing model', 'queue', '-'),
        ('Chronos-2 + work conformal (round 1)', 'chronos-2', 'split_static'), ('Interval oracle (tuned headroom)', 'oracle', '-'), ('Reactive (tuned headroom)', 'reactive', '-')]
FM = ['chronos-2', 'tirex', 'moirai-2.0-small', 'chronos-bolt-small']
rng = np.random.default_rng(0); rows = []
for fp in sorted(glob.glob(f'results/policies2_*{TAG}.csv')):
    P = pd.read_csv(fp); nm = P.trace.iloc[0]
    if TAG == '' and fp.endswith(f'{nm}.csv') is False: continue
    Hh = np.load(f'results/hourly2_{nm}{TAG}.npz')['h']        # cand x 3 x hours
    nh = Hh.shape[2]; B = 6; starts = np.arange(nh - B + 1)
    boots = [np.concatenate([np.arange(s, s + B) for s in rng.choice(starts, int(np.ceil(nh / B)))])[:nh] for _ in range(1000)]
    for (th, lead), g in P.groupby(['theta', 'delay_min']):
        lam = g.lam.iloc[0]; ref = g[g.policy == 'reactive'].iloc[0]
        def costs(c): h = Hh[int(c)]; return np.array([h[0, b].sum() + lam * h[1, b].sum() for b in boots])
        rc = costs(ref.cand)
        for lab, pol, mode in SHOW:
            if pol == 'TSFM': s = g[g.policy.isin(FM) & (g['mode'] == mode)]
            elif pol == 'EWMA': s = g[g.policy.str.startswith('ewma') & (g['mode'] == mode)]
            else: s = g[(g.policy == pol) & (g['mode'] == mode)]
            if not len(s): continue
            b = s.loc[s.cost.idxmin()]; ratio = costs(b.cand) / rc
            rows.append(dict(trace=nm, theta=th, lead=lead, policy=lab, cost_vs_reactive=b.cost / ref.cost, ci_lo=np.quantile(ratio, .025), ci_hi=np.quantile(ratio, .975),
                             viol_pct=100 * b.viol_rate, gpu_h=b.gpu_h, ups=b.ups))
S = pd.DataFrame(rows); S.to_csv(f'results/policy_summary2{TAG}.csv', index=False)
pd.set_option('display.width', 250)
for nm, x in S[S.theta == 1.0].groupby('trace'):
    print(f'\n=== {nm} (θ=1): cost vs reactive [95% CI], violation %')
    x = x.assign(cell=x.apply(lambda r: f"{r.cost_vs_reactive:.2f} [{r.ci_lo:.2f},{r.ci_hi:.2f}] {r.viol_pct:.2f}%", axis=1))
    print(x.pivot_table(index='policy', columns='lead', values='cell', aggfunc='first').reindex([s[0] for s in SHOW]).dropna(how='all').to_string())
