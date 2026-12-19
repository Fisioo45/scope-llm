import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import pandas as pd, numpy as np, matplotlib, matplotlib.ticker
matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = ['#257de0', '#f47230', '#00b894', '#f2a600']; INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True})
S = pd.read_csv('results/policy_summary.csv'); S = S[S.theta == 1.0]
T = {'G_all': 'GitHub Copilot agent (2026)', 'Z_code': 'Azure code (2024)', 'Z_conv': 'Azure conversation (2024)'}
P = [('SCOPE (TSFM, τ=0.95)', 'SCOPE: Chronos-2 + SLO-calibrated conformal'), ('AutoETS + SLO conformal (τ=0.95)', 'AutoETS + SLO-calibrated conformal'),
     ('TSFM + work conformal (round 1)', 'Chronos-2 + work-calibrated conformal'), ('Reactive (tuned headroom)', 'Reactive (tuned headroom)')]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
for ax, (tr, title) in zip(axs, T.items()):
    for c, (key, lab) in zip(C, P):
        g = S[(S.trace == tr) & (S.policy == key)].sort_values('lead')
        ax.plot(g.lead, g.cost_vs_reactive, color=c, lw=2, marker='o', ms=4.5, mec='white', mew=1, label=lab)
    ax.set_title(title, fontsize=9, color=INK); ax.set_xticks([0, 5, 15, 30, 55]); ax.set_xlabel('Provisioning lead time (min)')
    ax.set_yscale('log'); ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3]); ax.set_yticklabels(['0.5', '0.75', '1', '1.5', '2', '3']); ax.set_ylim(0.45, 3.4); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axs[0].set_ylabel('Total cost relative to reactive (log scale)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=8, labelcolor=INK2)
fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig('figs/fig_sim_cost.png', dpi=200); fig.savefig('figs/fig_sim_cost.pdf'); print('ok')
