"""Publication figures: vector EPS/PDF and 800-dpi TIFF (LZW) in figs/paper/.
Fig. 1 SCOPE overview, Fig. 2 forecast ranks, Fig. 3 pooled-dispatch cost, Fig. 4 dispatch study, Fig. 5 GPU validation.
Fig. 5 uses the GPU replay results (gpu/sim_vs_real_*.csv on the GPU machine), copied below as inline numbers."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker as mt
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = 'figs/paper'; os.makedirs(OUT, exist_ok=True)
C = ['#257de0', '#f47230', '#00b894', '#f2a600']; INK, INK2, GRID, GREY = '#191919', '#666666', '#e6e6e6', '#9a9a9a'
plt.rcParams.update({'font.size': 8, 'font.family': 'DejaVu Sans', 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
                     'grid.linewidth': 0.6, 'axes.axisbelow': True, 'ps.fonttype': 42, 'pdf.fonttype': 42})
FULL, HALF = 6.9, 3.35   # inches: page width and one column


def save(fig, name):
    fig.savefig(f'{OUT}/{name}.pdf'); fig.savefig(f'{OUT}/{name}.eps')
    fig.savefig(f'{OUT}/{name}.tiff', dpi=800, pil_kwargs={'compression': 'tiff_lzw'}); fig.savefig(f'{OUT}/{name}.png', dpi=200)
    plt.close(fig); print('saved', name)


# Fig. 1: SCOPE overview
fig, ax = plt.subplots(figsize=(FULL, 2.6)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 38)
def box(x, y, w, h, title, body, accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.3,rounding_size=1.0', fc='#eaf2fc' if accent else 'white',
                                ec=C[0] if accent else INK2, lw=1.1))
    ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', fontsize=7.5, fontweight='bold', color=INK)
    ax.text(x + w / 2, y + h - 6.0, body, ha='center', va='top', fontsize=6.5, color=INK2, linespacing=1.4)
def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.0, shrinkA=1, shrinkB=1))
fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.99)
box(0.7, 20, 18, 15, 'Request trace', 'arrival time,\nprompt and output\ntokens per request')
box(0.7, 1, 18, 15, 'Interval load', r'$y_j$: work per 5 min,' + '\nsum of c + R·g')
box(23.5, 20, 25, 15, 'SLO-required capacity', r'$Y^*_j$: least capacity with' + '\n≤1% of requests waiting\n>2 s, under dispatcher D')
box(23.5, 1, 25, 15, 'Zero-shot TSFM', 'quantile forecast of y\n0–55 min ahead,\nno training')
box(57, 9.5, 23, 17, 'Conformal step', r'score $(Y^*_j - q_{0.9})\,/\,\sigma$' + '\nrolling window, per lead\n' + r'$U = q_{0.9} + Q_{\tau}\cdot\sigma$', accent=True)
box(84.5, 9.5, 14.8, 17, 'Provisioning', r'replicas $\lceil U / \Delta\mu \rceil$' + '\nordered one\nlead ahead')
arrow(19.1, 27.5, 23.1, 27.5); arrow(19.1, 8.5, 23.1, 8.5); arrow(48.9, 27.5, 56.6, 21.5); arrow(48.9, 8.5, 56.6, 14.5); arrow(80.4, 18, 84.1, 18)
ax.text(52.9, 27.3, 'target', fontsize=6.5, color=INK2, ha='center', va='bottom')
ax.text(52.9, 8.0, 'forecast', fontsize=6.5, color=INK2, ha='center', va='top')
ax.text(68.5, 28.6, 'calibrated to ' + r'$Y^*_j$' + ', not to ' + r'$y_j$', ha='center', fontsize=6.5, color=C[0])
save(fig, 'fig1_scope_overview')

# Fig. 2: mean WQL ranks with Nemenyi critical difference
FM = ['chronos-2', 'chronos-bolt-base', 'chronos-bolt-small', 'chronos-bolt-tiny', 'timesfm-2.5', 'tirex', 'moirai-2.0-small']
ML = ['lgbm', 'lstm', 'gru', 'nhits', 'patchtst', 'dlinear']
NAME = {'chronos-2': 'Chronos-2', 'chronos-bolt-base': 'Chronos-Bolt base', 'chronos-bolt-small': 'Chronos-Bolt small', 'chronos-bolt-tiny': 'Chronos-Bolt tiny',
        'timesfm-2.5': 'TimesFM 2.5', 'tirex': 'TiRex', 'moirai-2.0-small': 'Moirai 2.0 small', 'lgbm': 'LightGBM', 'lstm': 'LSTM', 'gru': 'GRU', 'nhits': 'N-HiTS',
        'patchtst': 'PatchTST', 'dlinear': 'DLinear', 'mstl': 'MSTL', 'autotheta': 'AutoTheta', 'autoarima': 'AutoARIMA', 'autoets': 'AutoETS',
        'snaive': 'Seasonal Naive', 'naive': 'Naive'}
rk = pd.read_csv('results/ranks_wql.csv', index_col=0).iloc[:, 0].sort_values(ascending=False)
CD = float(open('results/cd.txt').read().split(',')[0])
fig, ax = plt.subplots(figsize=(HALF, 3.7))
col = [C[0] if m in FM else C[1] if m in ML else GREY for m in rk.index]
ax.hlines(range(len(rk)), 1, rk.values, color=GRID, lw=1); ax.scatter(rk.values, range(len(rk)), s=26, c=col, edgecolor='white', lw=1, zorder=3)
ax.set_yticks(range(len(rk))); ax.set_yticklabels([NAME[m] for m in rk.index], color=INK, fontsize=7)
best = rk.min(); ax.plot([best, best + CD], [len(rk) - 0.3] * 2, color=INK, lw=1.6)
ax.text(best + CD / 2, len(rk) - 0.05, f'critical difference {CD:.2f}', ha='center', va='bottom', color=INK, fontsize=6.5)
ax.set_xlabel('Mean WQL rank (lower is better)'); ax.set_xlim(1, 19); ax.set_ylim(-0.7, len(rk) + 0.9); ax.grid(axis='y', visible=False)
for c, lab in zip([C[0], C[1], GREY], ['Zero-shot foundation model', 'Trained ML / deep model', 'Statistical']): ax.scatter([], [], s=26, c=c, label=lab)
ax.legend(frameon=False, loc='upper right', fontsize=6.5, labelcolor=INK2, bbox_to_anchor=(1.0, 0.93))
fig.tight_layout(); save(fig, 'fig2_forecast_ranks')

# Fig. 3: cost relative to reactive under pooled dispatch
T = {'G_all': 'Copilot agent (2026)', 'Z_code': 'Azure code (2024)', 'Z_conv': 'Azure conversation (2024)', 'L_mm': 'Azure multimodal (2024)'}
S = pd.read_csv('results/policy_summary2.csv'); S = S[S.theta == 1.0]
P = [('SCOPE (Chronos-2, τ=0.95)', 'SCOPE (Chronos-2), 95% CI', C[0]), ('EWMA + SLO calibration (τ=0.95)', 'EWMA + SLO calibration', C[2]),
     ('AutoETS + SLO calibration (τ=0.95)', 'AutoETS + SLO calibration', C[3]), ('EWMA + UCB margin', 'EWMA + UCB margin', C[1])]
fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.45), sharey=True)
for ax, t in zip(axs, T):
    ax.axhline(1, color=INK2, lw=0.9, ls=(0, (3, 3)))
    for key, lab, c in P:
        g = S[(S.trace == t) & (S.policy == key)].sort_values('lead')
        if 'SCOPE' in key:
            ax.errorbar(g.lead, g.cost_vs_reactive, yerr=[g.cost_vs_reactive - g.ci_lo, g.ci_hi - g.cost_vs_reactive], fmt='none', ecolor=c, elinewidth=0.9, capsize=2, zorder=4)
        ax.plot(g.lead, g.cost_vs_reactive, color=c, lw=1.6 if 'SCOPE' in key else 1.0, marker='o', ms=3.2, mec='white', mew=0.7, label=lab, zorder=5 if 'SCOPE' in key else 3)
    ax.set_title(T[t], fontsize=7.5, color=INK); ax.set_xticks([0, 15, 30, 55]); ax.set_xlabel('Lead time (min)')
    ax.set_yscale('log'); ax.set_yticks([0.5, 0.75, 1, 1.5, 2]); ax.yaxis.set_major_formatter(mt.FormatStrFormatter('%g'))
    ax.yaxis.set_minor_locator(mt.NullLocator()); ax.set_ylim(0.4, 2.2)
axs[0].set_ylabel('Cost / reactive (log scale)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=7, labelcolor=INK2)
fig.tight_layout(rect=(0, 0.09, 1, 1)); save(fig, 'fig3_pooled_cost')

# Fig. 4: dispatch study (SCOPE with Chronos-2; matched target unless noted)
D = [('', 'Pooled queue', C[0], '-'), ('_jsq2', 'Power of two choices', C[2], '-'), ('_rlb', 'Random, matched target', C[1], '-'),
     ('_rlb', 'Random, pooled target', GREY, (0, (3, 2)))]
fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.45), sharey=True)
for ax, t in zip(axs, T):
    ax.axhline(1, color=INK2, lw=0.9, ls=(0, (3, 3)))
    for tag, lab, c, ls in D:
        tg = tag + ('_l1' if (t == 'L_mm' and tag) else '')
        R = pd.read_csv(f'results/policy_summary2{tg}.csv'); R = R[(R.theta == 1.0) & (R.trace == t)]
        pol = 'SCOPE, pooled target under RLB (Chronos-2)' if 'pooled target' in lab else 'SCOPE (Chronos-2, τ=0.95)'
        g = R[R.policy == pol].sort_values('lead')
        if not len(g): continue
        ax.plot(g.lead, g.cost_vs_reactive, color=c, lw=1.4, ls=ls, marker='o', ms=3, mec='white', mew=0.6, label=lab)
        if 'pooled target' in lab:
            v = g.viol_pct.iloc[-1]; ax.annotate(f'{v:.0f}% viol.', (g.lead.iloc[-1], g.cost_vs_reactive.iloc[-1]), xytext=(-2, 6),
                                                 textcoords='offset points', ha='right', fontsize=6, color=INK2)
    ax.set_title(T[t] + (' *' if t == 'L_mm' else ''), fontsize=7.5, color=INK); ax.set_xticks([0, 15, 30, 55]); ax.set_xlabel('Lead time (min)')
    ax.set_yscale('log'); ax.set_yticks([0.5, 1, 2, 4, 8]); ax.yaxis.set_major_formatter(mt.FormatStrFormatter('%g'))
    ax.yaxis.set_minor_locator(mt.NullLocator()); ax.set_ylim(0.4, 9)
axs[0].set_ylabel('SCOPE cost / reactive (log scale)')
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=7, labelcolor=INK2)
fig.text(0.995, 0.005, r'* per-replica runs with $L_{nom} = 1$', ha='right', fontsize=6, color=INK2)
fig.tight_layout(rect=(0, 0.09, 1, 1)); save(fig, 'fig4_dispatch')

# Fig. 5: GPU replay vs fluid simulator (RTX 4060, vLLM, Qwen2.5-1.5B); rates in %, constant R = 1.8 in the simulator
from matplotlib.lines import Line2D
az = [  # policy, schedule target, violations measured, violations simulated
    ('SCOPE', 'pooled', .75, 2.17), ('Reactive', 'pooled', .73, 1.73), ('EWMA + UCB', 'pooled', .85, 2.04),            # 06:00, 15 min lead
    ('SCOPE', 'pooled', 5.79, 9.24), ('Reactive', 'pooled', .25, .49), ('EWMA + UCB', 'pooled', 17.54, 31.13), ('Static peak', 'pooled', 29.57, 51.43),  # 18:00, 55 min
    ('SCOPE', 'matched', .06, 0), ('Reactive', 'matched', .16, .31), ('SCOPE', 'matched', .15, .36), ('Reactive', 'matched', .16, 0)]
cp = pd.DataFrame([('SCOPE', 59.13, 1.44, 67.09), ('Reactive', 586.09, 1.98, 563.26), ('EWMA + UCB', 1311.39, 9.78, 1308.17), ('Static peak', 884.70, 2.44, 826.22)],
                  columns=['pol', 'gpu', 'const', 'ctx'])  # Copilot, matched load: p95 queueing delay (s)
ST = {'SCOPE': ('#1f6fd0', 'o'), 'Reactive': ('#d9540f', 's'), 'EWMA + UCB': ('#008a6e', '^'), 'Static peak': ('#6B6B6B', 'D')}; lo = .05
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.35, 3.05), gridspec_kw=dict(wspace=.5, left=.09, right=.985, top=.9, bottom=.4))
a1.plot([.03, 100], [.03, 100], color='#6B6B6B', lw=.9, ls=(0, (3, 3)), zorder=1); a1.axvline(1, color='#c8c8c8', lw=.8); a1.axhline(1, color='#c8c8c8', lw=.8)
for pol, target, g, s in az:
    c, m = ST[pol]; a1.plot(g, max(s, lo), m, ms=5.8, mfc=c if target == 'pooled' else 'white', mec=c, mew=1.3, zorder=3)
a1.set(xscale='log', yscale='log', xlim=(.03, 100), ylim=(.03, 100), xlabel='Violations on the GPU (%)', ylabel='Violations, simulator (%)')
a1.set_xticks([.1, 1, 10, 100], ['0.1', '1', '10', '100']); a1.set_yticks([lo, .1, 1, 10, 100], ['0', '0.1', '1', '10', '100']); a1.minorticks_off(); a1.grid(False)
a1.set_title('a  Azure code', loc='left', fontsize=9, color=INK)
h = [Line2D([], [], ls='', marker=m, ms=5.8, mfc=c, mec=c, label=p) for p, (c, m) in ST.items()] + [Line2D([], [], ls='', marker='o', ms=5.8, mfc='white', mec='#333333', mew=1.3, label='open: matched target')]
a1.legend(handles=h, loc='upper left', bbox_to_anchor=(-.12, -.3), ncol=2, frameon=False, handletextpad=.2, columnspacing=.9)
y = np.arange(4)[::-1]
for v, lab, c, m, fc, d in [('gpu', 'GPU, measured', '#222222', 'o', '#222222', .17), ('ctx', 'simulator, long-prompt cost', '#1f6fd0', 'D', '#1f6fd0', -.02), ('const', 'simulator, constant cost', '#d9540f', 's', 'white', -.02)]:
    a2.plot(cp[v], y + d, m, ms=5.5, mfc=fc, mec=c, mew=1.3, ls='', label=lab, zorder=3)
a2.set(xscale='log', xlim=(.7, 3500), ylim=(-.6, 3.6), xlabel='p95 queueing delay (s)'); a2.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1k']); a2.minorticks_off(); a2.set_yticks(y, cp.pol); a2.grid(axis='y', visible=False)
a2.set_title('b  Copilot, 6,000-token prompts', loc='left', fontsize=9, color=INK); a2.legend(loc='upper left', bbox_to_anchor=(-.12, -.3), frameon=False, handletextpad=.2)
save(fig, 'fig5_gpu_validation')
