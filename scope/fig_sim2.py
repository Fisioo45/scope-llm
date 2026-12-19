"""Figure: total cost relative to the tuned reactive autoscaler vs provisioning lead time, with 95% block-bootstrap CIs."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import pandas as pd, numpy as np, matplotlib, matplotlib.ticker
matplotlib.use('Agg'); import matplotlib.pyplot as plt
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
C = ['#257de0', '#f47230', '#00b894', '#f2a600']; INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True})
S = pd.read_csv(f'results/policy_summary2{TAG}.csv'); S = S[S.theta == 1.0]
T = {'G_all': 'GitHub Copilot agent (2026)', 'Z_code': 'Azure code (2024)', 'Z_conv': 'Azure conversation (2024)', 'L_mm': 'Azure multimodal (2024)'}
P = [('SCOPE (Chronos-2, τ=0.95)', 'SCOPE (Chronos-2, SLO-calibrated)'), ('EWMA + SLO calibration (τ=0.95)', 'EWMA + SLO calibration'),
     ('EWMA + UCB margin', 'EWMA + UCB margin'), ('AutoETS + SLO calibration (τ=0.95)', 'AutoETS + SLO calibration')]
tr = [t for t in T if t in S.trace.unique()]
fig, axs = plt.subplots(1, len(tr), figsize=(3.3 * len(tr), 3.4), sharey=True); axs = np.atleast_1d(axs)
for ax, t in zip(axs, tr):
    ax.axhline(1, color=INK2, lw=1, ls=(0, (3, 3)))
    for c, (key, lab) in zip(C, P):
        g = S[(S.trace == t) & (S.policy == key)].sort_values('lead')
        ax.fill_between(g.lead, g.ci_lo, g.ci_hi, color=c, alpha=0.15, lw=0)
        ax.plot(g.lead, g.cost_vs_reactive, color=c, lw=2, marker='o', ms=4.5, mec='white', mew=1, label=lab)
    ax.set_title(T[t], fontsize=9, color=INK); ax.set_xticks([0, 5, 15, 30, 55]); ax.set_xlabel('Provisioning lead time (min)')
    ax.set_yscale('log'); ax.set_yticks([0.5, 0.75, 1, 1.5, 2]); ax.set_yticklabels(['0.5', '0.75', '1', '1.5', '2']); ax.set_ylim(0.4, 2.2)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
axs[0].set_ylabel('Cost relative to reactive (log; 1 = reactive)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=8, labelcolor=INK2)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f'figs/fig_sim_cost2{TAG}.png', dpi=200); fig.savefig(f'figs/fig_sim_cost2{TAG}.pdf'); print('ok')
