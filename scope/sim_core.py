# Request-level fluid-queue simulator + provisioning policies (incl. DCCP: delay-aware, cost-calibrated conformal provisioning).
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np
from numba import njit
from sim_series import load_req, work_series, sim_origins, R_DEC
STEP = 300; L_NOM = float(os.environ.get('SCOPE_LNOM', '10')); T_Q = float(os.environ.get('SCOPE_TQ', '2.0'))
TAU_GRID = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995])
HEAD_GRID = np.array([1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 5.0])

@njit(cache=True)
def fluid(a, cap):
    B = np.empty(a.shape[0]); b = 0.0
    for s in range(a.shape[0]):
        b = b + a[s] - cap[s]
        if b < 0.0: b = 0.0
        B[s] = b
    return B

class Trace:
    def __init__(self, name):
        t, c, g = load_req(name); self.name = name
        self.y = work_series(name); self.o, self.te0, self.cal0 = sim_origins(name, len(self.y))
        self.sec = t.astype(np.int64); w = c + R_DEC * g
        S = len(self.y) * STEP; self.a = np.bincount(self.sec, weights=w, minlength=S)[:S]
        self.nreq = np.bincount(self.sec, minlength=S)[:S].astype(np.float64)
        cal = self.y[self.cal0:self.te0]
        self.mu = cal.mean() / STEP / L_NOM                     # replica capacity: mean calibration load = L_NOM replicas
        self.req_per_h = self.nreq[self.cal0 * STEP:self.te0 * STEP].sum() / ((self.te0 - self.cal0) * STEP / 3600)
    def evaluate(self, r, j0, j1):
        """r: replicas for intervals j0..j1-1. Returns GPU-hours, violation count, request count, p99 delay (s)."""
        r = np.maximum(r, 1); cap = np.repeat(r * self.mu, STEP)
        a = self.a[j0 * STEP:j1 * STEP]; B = fluid(a, cap); d = B / cap
        n = self.nreq[j0 * STEP:j1 * STEP]
        viol = float((n * (d > T_Q)).sum())
        order = np.argsort(d); cum = np.cumsum(n[order]); p99 = d[order][np.searchsorted(cum, 0.99 * cum[-1])] if cum[-1] > 0 else 0.0
        return dict(gpu_h=float(r.sum() * STEP / 3600), viol=viol, nreq=float(n.sum()), p99=float(p99))

def cost(ev, lam): return ev['gpu_h'] + lam * ev['viol']

def bounds_conformal(tr, q, k, tau, mode, gamma=0.005, win=None):
    """Upper bounds U[j] for intervals j = o+k decided at origin o (o in tr.o). mode: raw | split_static | dccp | dccp_aci."""
    o = tr.o; y = tr.y; qk = q[:, k, :]; q90 = qk[:, 8]; sig = np.maximum(qk[:, 8] - qk[:, 0], 1e-6 * y[tr.cal0:tr.te0].mean() + 1e-9)
    tgt = y[o + k]; s = (tgt - q90) / sig; n = len(o)
    if mode == 'raw':
        lv = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]); i = np.argmin(np.abs(lv - min(tau, 0.9))); return qk[:, i]
    if mode == 'split_static':  # round-1 method: scores pooled over horizons, frozen calibration window
        m = (o >= tr.cal0) & (o + k < tr.te0); c = np.quantile(s[m], tau); return q90 + c * sig
    U = np.full(n, np.nan); W = win or (tr.te0 - tr.cal0); a_t = 1 - tau
    for i in range(n):
        lo = max(0, i - k - W); hi = i - k                    # scores whose targets are already observed at origin i
        if hi - lo < 20: U[i] = q90[i]; continue
        S = s[lo:hi]
        if mode == 'dccp':
            c = np.quantile(S, tau)
        else:
            c = np.quantile(S, min(max(1 - a_t, 0.5), 0.999))
        U[i] = q90[i] + c * sig[i]
        if mode == 'dccp_aci' and i - k - 1 >= 0 and not np.isnan(U[i - k - 1]):   # delayed feedback
            err = float(tgt[i - k - 1] > U[i - k - 1]); a_t = a_t + gamma * ((1 - tau) - err)
    return U

def replicas_from_bounds(tr, U, k):
    """interval j = o + k gets ceil(U / (STEP*mu)); returns array aligned to intervals o[0]+k .. o[-1]+k."""
    return np.ceil(np.maximum(U, 0) / (STEP * tr.mu))

@njit(cache=True)
def _req_cap(a, n, eps, tq, lo0, hi0):
    """Minimal per-second capacity so that <= eps of requests in this interval wait > tq (fluid queue from empty)."""
    tot = n.sum()
    if tot == 0: return 0.0
    lo, hi = lo0, hi0
    for _ in range(40):
        mid = 0.5 * (lo + hi); b = 0.0; bad = 0.0
        for s in range(a.shape[0]):
            b = b + a[s] - mid
            if b < 0.0: b = 0.0
            if b / mid > tq: bad += n[s]
        if bad <= eps * tot: hi = mid
        else: lo = mid
    return hi

@njit(cache=True)
def required_capacity(a, n, step, eps, tq):
    J = a.shape[0] // step; out = np.zeros(J)
    for j in range(J):
        aj = a[j * step:(j + 1) * step]; nj = n[j * step:(j + 1) * step]
        if aj.sum() == 0: continue
        out[j] = _req_cap(aj, nj, eps, tq, 1e-9, aj.max() * 1.01 + 1.0) * step   # in work units per interval
    return out

def ystar(tr, eps=0.01):
    fp = f'sim/ystar_{tr.name}_tq{T_Q:g}_eps{eps:g}_r{R_DEC:g}.npy'
    if os.path.exists(fp): return np.load(fp)
    v = required_capacity(tr.a, tr.nreq, STEP, eps, T_Q); np.save(fp, v); return v

def bounds_slo(tr, q, k, tau, mode, ys, gamma=0.005):
    """SLO-calibrated conformal bounds: scores against required capacity ys (not mean work). Rolling, horizon-specific."""
    o = tr.o; y = tr.y; qk = q[:, k, :]; q90 = qk[:, 8]; sig = np.maximum(qk[:, 8] - qk[:, 0], 1e-6 * y[tr.cal0:tr.te0].mean() + 1e-9)
    tgt = ys[o + k]; s = (tgt - q90) / sig; n = len(o); U = np.full(n, np.nan); W = tr.te0 - tr.cal0; a_t = 1 - tau
    for i in range(n):
        lo = max(0, i - k - W); hi = i - k
        if hi - lo < 20: U[i] = q90[i]; continue
        lev = tau if mode == 'slo' else min(max(1 - a_t, 0.5), 0.999)
        U[i] = q90[i] + np.quantile(s[lo:hi], lev) * sig[i]
        if mode == 'slo_aci' and i - k - 1 >= 0 and not np.isnan(U[i - k - 1]):
            a_t = a_t + gamma * ((1 - tau) - float(tgt[i - k - 1] > U[i - k - 1]))
    return U
