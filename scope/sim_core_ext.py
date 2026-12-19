"""Extensions for the request-level study: SLO-calibrated conformal with Mondrian groups, BACC and Poisson-queue baselines,
start-up (cold-start) cost and hourly accounting for block bootstrap."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np
from numba import njit
from sim_core import STEP, fluid, replicas_from_bounds

STARTUP_MIN = float(os.environ.get('SCOPE_STARTUP_MIN', '2'))   # GPU minutes charged per added replica on top of the lead time
HOUR0 = {'Z_code': 0, 'Z_conv': 0, 'G_all': 0, 'L_mm': 12, 'A_all': 0, 'B_all': 0}   # UTC hour at trace index 0

def evaluate_full(tr, r, j0, j1, lead_min, T_Q):
    """GPU-hours incl. start-up cost, violations, request count, p99 queueing delay, scale-ups; plus hourly arrays."""
    r = np.maximum(np.nan_to_num(r[j0:j1], nan=1.0), 1); cap = np.repeat(r * tr.mu, STEP)
    a = tr.a[j0 * STEP:j1 * STEP]; B = fluid(a, cap); d = B / cap; n = tr.nreq[j0 * STEP:j1 * STEP]
    bad = n * (d > T_Q)
    ups = np.maximum(np.diff(np.concatenate([[r[0]], r])), 0)
    gpu_int = r * STEP / 3600 + ups * (lead_min + STARTUP_MIN) / 60      # replicas paid from the moment they are ordered
    per_h = 3600 // STEP; H = len(r) // per_h
    hg = gpu_int[:H * per_h].reshape(H, per_h).sum(1); hv = bad.reshape(-1, STEP).sum(1)[:H * per_h].reshape(H, per_h).sum(1)
    hn = n.reshape(-1, STEP).sum(1)[:H * per_h].reshape(H, per_h).sum(1)
    order = np.argsort(d); cum = np.cumsum(n[order]); p99 = float(d[order][np.searchsorted(cum, 0.99 * cum[-1])]) if cum[-1] > 0 else 0.0
    return dict(gpu_h=float(gpu_int.sum()), viol=float(bad.sum()), nreq=float(n.sum()), p99=p99, ups=float(ups.sum()), hg=hg, hv=hv, hn=hn)

def groups_level(q, k, o, hist_end):
    """Mondrian groups by forecast level: terciles of the median forecast, thresholds from the pre-test history."""
    m = q[:, k, 4]; ref = m[:hist_end]; t1, t2 = np.quantile(ref, [1 / 3, 2 / 3])
    return np.digitize(m, [t1, t2])

def groups_hour(name, o, k, block_h=6):
    """Mondrian groups by time of day (blocks of block_h hours) of the target interval."""
    hours = ((o + k) * STEP / 3600 + HOUR0.get(name, 0)) % 24
    return (hours // block_h).astype(int)

def bounds_slo_mondrian(tr, q, k, tau, ys, g, W=None, min_n=30):
    """SLO-calibrated conformal, rolling window, scores conditioned on group g (fallback: pooled window)."""
    o = tr.o; y = tr.y; qk = q[:, k, :]; q90 = qk[:, 8]; sig = np.maximum(qk[:, 8] - qk[:, 0], 1e-6 * y[tr.cal0:tr.te0].mean() + 1e-9)
    s = (ys[o + k] - q90) / sig; n = len(o); U = np.full(n, np.nan); W = W or 2 * (tr.te0 - tr.cal0)
    for i in range(n):
        lo = max(0, i - k - W); hi = i - k
        if hi - lo < 20: U[i] = q90[i]; continue
        S = s[lo:hi]; G = g[lo:hi]; Sg = S[G == g[i]]
        U[i] = q90[i] + np.quantile(Sg if len(Sg) >= min_n else S, tau) * sig[i]
    return U

@njit(cache=True)
def fluid_interval(a, cap, b0, nreq, tq):
    """One interval of the fluid queue starting from backlog b0; returns end backlog and violating requests."""
    b = b0; bad = 0.0
    for s in range(a.shape[0]):
        b = b + a[s] - cap
        if b < 0.0: b = 0.0
        if b / cap > tq: bad += nreq[s]
    return b, bad

def bacc_policy(tr, q, k, v_target, T_Q, kp=0.05, ki=0.005, gamma=0.01, alpha0=0.1):
    """Reimplementation of BACC (budget-aware calibration and control): ACI on workload coverage wraps the forecaster;
    a PI controller paces the ACI miscoverage target by the request-violation budget burn. Runs online, interval by interval."""
    o = tr.o; y = tr.y; n = len(o); qk = q[:, k, :]; q90 = qk[:, 8]; sig = np.maximum(qk[:, 8] - qk[:, 0], 1e-6 * y[tr.cal0:tr.te0].mean() + 1e-9)
    s = (y[o + k] - q90) / sig; W = tr.te0 - tr.cal0
    r = np.full(len(y), np.nan); a_t = alpha0; target = alpha0; integ = 0.0; b = 0.0; used = 0.0; seen = 0.0
    j_first = o[0] + k
    for i in range(n):
        j = o[i] + k
        lo = max(0, i - k - W); hi = i - k
        c = np.quantile(s[lo:hi], 1 - min(max(a_t, 0.001), 0.5)) if hi - lo >= 20 else 0.0
        r[j] = max(1.0, np.ceil(max(q90[i] + c * sig[i], 0) / (STEP * tr.mu)))
        # interval j is realised: simulate it with the policy's own capacity (online)
        a = tr.a[j * STEP:(j + 1) * STEP]; nr = tr.nreq[j * STEP:(j + 1) * STEP]
        b, bad = fluid_interval(a, r[j] * tr.mu, b, nr, T_Q); used += bad; seen += nr.sum()
        # feedback for horizon-k scores arrives k+1 intervals later (handled via the window above); ACI on workload coverage
        if i - k - 1 >= 0:
            jj = o[i - k - 1] + k
            if not np.isnan(r[jj]): a_t = a_t + gamma * (target - float(y[jj] > r[jj] * STEP * tr.mu))
        # PI pacing of the target by budget burn (violations per request relative to budget)
        if seen > 0:
            err = (used / seen) / v_target - 1.0; integ = np.clip(integ + err, -50, 50)
            target = float(np.clip(alpha0 - kp * err - ki * integ, 0.001, 0.5))
    return r

def queue_policy(tr, k, eps, T_Q):
    """Poisson-arrival queueing baseline (re-estimated each interval from the last observed interval, with lead k):
    smallest r with rho * exp(-(r*mu - lam*w) * T_Q / w) <= eps (M/M/1-type tail for the pooled fluid server)."""
    y = tr.y; n = len(y); r = np.full(n, np.nan)
    nr_int = tr.nreq.reshape(-1, STEP).sum(1)[:n]
    for j in range(k + 1, n):
        jj = j - k - 1; lam = nr_int[jj] / STEP
        if lam <= 0: r[j] = 1; continue
        w = y[jj] / max(nr_int[jj], 1); load = lam * w
        rr = max(1, int(np.ceil(load / tr.mu)))
        while True:
            C = rr * tr.mu; rho = load / C
            if rho < 1 and rho * np.exp(-(C - load) * T_Q / w) <= eps: break
            rr += 1
            if rr > 10000: break
        r[j] = rr
    return r
