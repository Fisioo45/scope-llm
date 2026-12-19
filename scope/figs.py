import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = ['#257de0', '#f47230', '#00b894', '#f2a600']; INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True})
FM = ['chronos-2', 'chronos-bolt-base', 'chronos-bolt-small', 'chronos-bolt-tiny', 'timesfm-2.5', 'tirex', 'moirai-2.0-small']
ML = ['lgbm', 'lstm', 'gru', 'nhits', 'patchtst', 'dlinear']
NAME = {'chronos-2': 'Chronos-2', 'chronos-bolt-base': 'Chronos-Bolt base', 'chronos-bolt-small': 'Chronos-Bolt small', 'chronos-bolt-tiny': 'Chronos-Bolt tiny',
        'timesfm-2.5': 'TimesFM 2.5', 'tirex': 'TiRex', 'moirai-2.0-small': 'Moirai 2.0 small', 'lgbm': 'LightGBM', 'lstm': 'LSTM', 'gru': 'GRU', 'nhits': 'N-HiTS',
        'patchtst': 'PatchTST', 'dlinear': 'DLinear', 'mstl': 'MSTL', 'autotheta': 'AutoTheta', 'autoarima': 'AutoARIMA', 'autoets': 'AutoETS', 'snaive': 'Seasonal Naive', 'naive': 'Naive'}
# Fig 1: mean ranks + Nemenyi CD
rk = pd.read_csv('results/ranks_wql.csv', index_col=0).iloc[:, 0].sort_values(ascending=False)
CD = float(open('results/cd.txt').read().split(',')[0])
fig, ax = plt.subplots(figsize=(6.2, 4.6))
col = [C[0] if m in FM else C[1] if m in ML else C[2] for m in rk.index]
ax.hlines(range(len(rk)), 1, rk.values, color=GRID, lw=1); ax.scatter(rk.values, range(len(rk)), s=46, c=col, edgecolor='white', linewidth=1.5, zorder=3)
ax.set_yticks(range(len(rk))); ax.set_yticklabels([NAME[m] for m in rk.index], color=INK)
best = rk.min(); ax.plot([best, best + CD], [len(rk) - 0.4] * 2, color=INK, lw=2); ax.text(best + CD / 2, len(rk) - 0.1, f'Nemenyi CD = {CD:.2f}', ha='center', va='bottom', color=INK, fontsize=8)
ax.set_xlabel('Mean rank by WQL across 36 series (lower is better)'); ax.set_xlim(1, 19); ax.set_ylim(-0.7, len(rk) + 0.6); ax.grid(axis='y', visible=False)
for c, lab in zip(C[:3], ['Zero-shot foundation model', 'Trained ML / deep model', 'Statistical']): ax.scatter([], [], s=46, c=c, label=lab)
ax.legend(frameon=False, loc='upper right', fontsize=8, labelcolor=INK2)
fig.tight_layout(); fig.savefig('figs/fig_ranks.png', dpi=200); fig.savefig('figs/fig_ranks.pdf')
# Fig 3: coverage of one-sided upper bound vs target (TSFMs)
c = pd.read_csv('results/conformal.csv'); c = c[c.model.isin(FM)]
cov = c.groupby(['alpha', 'method']).coverage.mean().unstack()
fig, ax = plt.subplots(figsize=(6.2, 3.6)); x = np.arange(3); w = 0.26
for i, (m, lab) in enumerate([('raw', 'Model quantile'), ('split', 'Split conformal'), ('aci', 'Adaptive conformal (ACI)')]):
    v = cov.loc[[0.20, 0.10, 0.05], m].values * 100
    ax.scatter(x + (i - 1) * 0.22, v, s=60, color=C[i], edgecolor='white', linewidth=1.5, zorder=3, label=lab)
    for xi, vi in zip(x + (i - 1) * 0.22, v): ax.text(xi, vi + 0.6, f'{vi:.1f}', ha='center', va='bottom', fontsize=7.5, color=INK)
for j, t in enumerate([80, 90, 95]): ax.hlines(t, j - 0.4, j + 0.4, color=INK2, lw=1.2, ls=(0, (3, 2)))
ax.set_xticks(x); ax.set_xticklabels(['Target 80%', 'Target 90%', 'Target 95%'], color=INK); ax.set_ylim(78, 100); ax.set_xlim(-0.5, 2.7); ax.set_ylabel('Empirical coverage (%)')
ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc='upper left', ncol=3); ax.grid(axis='x', visible=False)
ax.text(2.43, 95, 'target', color=INK2, fontsize=7.5, va='center')
fig.tight_layout(); fig.savefig('figs/fig_coverage.png', dpi=200); fig.savefig('figs/fig_coverage.pdf')
print('ok')
