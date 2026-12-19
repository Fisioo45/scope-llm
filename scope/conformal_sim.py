# Conformal calibration (split CQR, ACI) + trace-driven GPU provisioning simulation.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, glob, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
ALPHAS = [0.05, 0.10, 0.20]

def upper_bounds(Y, qu, cal, alpha, method, sig=None, gamma=0.01):
    """Normalized one-sided CQR. Scores pooled over horizon steps: s = (y - qu) / sig, sig = local spread (q0.9 - q0.1)."""
    if method == 'raw': return qu
    s = (Y - qu) / sig
    n, H = Y.shape; idx_te = np.where(~cal)[0]; W = int(cal.sum())
    if method == 'split':
        sc = s[cal].ravel(); N = len(sc)
        c = np.quantile(sc, min(np.ceil((N + 1) * (1 - alpha)) / N, 1), method='higher')
        return qu + c * sig
    if method == 'aci':
        U = np.full((n, H), np.nan); a_t = alpha; hist = list(np.where(cal)[0])
        for i in idx_te:
            sc = s[hist[-W:]].ravel()
            c = np.quantile(sc, 1 - min(max(a_t, alpha / 2), 1), method="higher")
            U[i] = qu[i] + c * sig[i]
            a_t = a_t + gamma * (alpha - np.mean(Y[i] > U[i]))
            hist.append(i)
        return U

def run():
    rows, sim = [], []
    for fp in sorted(glob.glob('results/fc/*.npz')):
        uid, mn = os.path.basename(fp)[:-4].split('__'); fr = uid.split('_')[-1]
        z = np.load(fp); y = series(uid); orig = z['orig']; H = SPEC[fr]['H']; q = z['q']
        Y = np.stack([y[o:o + H] for o in orig]); cal = ~is_test(len(y), fr, orig)
        for alpha in ALPHAS:
            for meth in ['raw', 'split', 'aci']:
                # raw: model's own quantile (q0.9 for alpha<=0.10, q0.8 for 0.20; no 0.95 quantile available)
                qu = q[..., 7] if (meth == 'raw' and alpha == 0.20) else q[..., 8]
                sig = np.maximum(q[..., 8] - q[..., 0], 1e-3 * (np.abs(Y[cal]).mean() + 1)); U = upper_bounds(Y, qu, cal, alpha, meth, sig); U = np.maximum(U, 0)
                te = ~cal
                rows.append(dict(uid=uid, model=mn, freq=fr, alpha=alpha, method=meth,
                                 coverage=np.mean(Y[te] <= U[te]), rel_width=np.mean(U[te] - q[te][..., 4]) / (np.mean(Y[te]) + 1e-9)))
                # provisioning (tokens series, sub-hourly, all traffic)
                if '_all_tok_' in uid and fr in ('5min', '15min'):
                    for k in [1, 2, 4]:
                        C = np.median(Y[cal]) / k + 1e-9                     # replica capacity (tokens/interval)
                        r = np.ceil(U[te] / C)
                        sim.append(dict(uid=uid, model=mn, alpha=alpha, method=meth, cap_k=k, policy='forecast',
                                        **provision_stats(Y[te], r, C, fr)))
            if '_all_tok_' in uid and fr in ('5min', '15min') and mn == 'snaive' and alpha == 0.10:
                for k in [1, 2, 4]:
                    C = np.median(Y[cal]) / k + 1e-9; te = ~cal
                    last = np.array([y[o - 1] for o in orig[te]])[:, None] * np.ones((1, H))
                    peak = np.full_like(Y[te], np.max(Y[cal]))
                    for pol, D in [('reactive+20%', last * 1.2), ('reactive+50%', last * 1.5), ('static_peak', peak)]:
                        sim.append(dict(uid=uid, model='-', alpha=np.nan, method='-', cap_k=k, policy=pol, **provision_stats(Y[te], np.ceil(D / C), C, fr)))
    pd.DataFrame(rows).to_csv('results/conformal.csv', index=False)
    pd.DataFrame(sim).to_csv('results/provision.csv', index=False)

def provision_stats(Y, r, C, fr):
    cap = r * C; hrs = {'5min': 5 / 60, '15min': 0.25, '1h': 1.0}[fr]
    return dict(slo_viol=np.mean(Y > cap), unserved=np.sum(np.maximum(Y - cap, 0)) / np.sum(Y), gpu_hours=np.sum(r) * hrs,
                overprov=np.sum(np.maximum(cap - Y, 0)) / np.sum(Y))
if __name__ == '__main__': run()
