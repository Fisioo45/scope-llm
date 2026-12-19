"""Random load balancing (RLB, SCOPE_DISPATCH=rlb) and power-of-two-choices (SCOPE_DISPATCH=jsq2: of two random replicas,
the one with less work queued) dispatch. RLB: every request goes to one replica chosen uniformly at random, and every replica
has its own fluid queue (capacity mu). This is the dispatch model of the single-replica GPU replay; the pooled model of
sim_core assumes one shared queue for all replicas. Used with SCOPE_DISPATCH=rlb in run_policies2.py.

- A request's queueing delay is the work queued ahead of it on its replica (backlog at the start of its second plus
  earlier arrivals in that second) divided by mu; its own service time is not counted, as in the GPU measurement
  (TTFT minus the unloaded prefill time). Service within the arrival second is ignored, which errs on the safe side.
- evaluate_full_rlb: same outputs as sim_core_ext.evaluate_full, under RLB.
- ystar_rlb: SLO-required capacity under RLB (smallest replica count with <= eps of the interval's requests waiting
  > T_Q, queues started empty), expressed in work units so that replicas_from_bounds() maps it back to that count.
- bacc_policy_rlb: BACC with its online violation feedback simulated under RLB.
The replica choice of a request is u_i * r (u_i ~ U[0,1), fixed per request). Evaluation and the calibration target use
independent draws (seeds 0 and 1), so SCOPE does not see the assignment noise it is evaluated on."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np
from numba import njit
from sim_core import Trace, STEP, R_DEC
from sim_core_ext import STARTUP_MIN
from sim_series import load_req

NB = 6000; BW = 0.01     # delay histogram for p99: 10 ms bins up to 60 s, last bin = overflow


class TraceRLB(Trace):
    def __init__(self, name):
        super().__init__(name)
        t, c, g = load_req(name)
        self.w = (c + R_DEC * g).astype(np.float64)
        S = len(self.y) * STEP
        self.ridx = np.searchsorted(t.astype(np.int64), np.arange(S + 1)).astype(np.int64)   # requests of second s: ridx[s]:ridx[s+1]
        self.u_eval = np.random.default_rng(0).random(len(t)).astype(np.float32)
        self.u_cal = np.random.default_rng(1).random(len(t)).astype(np.float32)
        self.u_eval2 = np.random.default_rng(2).random(len(t)).astype(np.float32) if DCH == 2 else self.u_eval
        self.u_cal2 = np.random.default_rng(3).random(len(t)).astype(np.float32) if DCH == 2 else self.u_cal
        del t, c, g


@njit(cache=True)
def _rlb_run(w, u, u2, dch, ridx, s0, r_int, step, mu, tq, b, acc, cnt, hist, bad_int, n_int):
    """Simulate intervals with replica counts r_int (one per interval) from second s0. State b (backlog per replica slot)
    is carried in and out; slots >= r drain without arrivals. Fills bad_int/n_int per interval and the delay histogram."""
    K = b.shape[0]
    for j in range(r_int.shape[0]):
        r = r_int[j]; bad = 0.0; nn = 0.0
        for s in range(s0 + j * step, s0 + (j + 1) * step):
            i0 = ridx[s]; i1 = ridx[s + 1]
            if i1 > i0:
                for k in range(r):
                    acc[k] = 0.0
                for i in range(i0, i1):
                    k = int(u[i] * r)
                    if k >= r: k = r - 1
                    if dch == 2:                       # power of two choices: the sampled replica with less work queued
                        k2 = int(u2[i] * r)
                        if k2 >= r: k2 = r - 1
                        if b[k2] + acc[k2] < b[k] + acc[k]: k = k2
                    d = (b[k] + acc[k]) / mu           # wait before service: backlog + earlier arrivals this second
                    nn += 1.0
                    if d > tq: bad += 1.0
                    hb = int(d / 0.01)
                    if hb >= hist.shape[0]: hb = hist.shape[0] - 1
                    hist[hb] += 1.0
                    acc[k] += w[i]
            for k in range(K):
                a = 0.0
                if k < r and i1 > i0: a = acc[k]
                v = b[k] + a - mu
                if v < 0.0: v = 0.0
                b[k] = v
        bad_int[j] = bad; n_int[j] = nn


DCH = 2 if os.environ.get('SCOPE_DISPATCH', 'pooled') == 'jsq2' else 1


def _sim(tr, r, j0, u, b=None, u2=None):
    r_int = np.maximum(np.nan_to_num(np.asarray(r, dtype=np.float64), nan=1.0), 1).astype(np.int64)
    K = int(r_int.max()) + 1
    if b is not None: K = max(K, b.shape[0])
    if b is None: b = np.zeros(K)
    elif b.shape[0] < K: b = np.concatenate([b, np.zeros(K - b.shape[0])])
    acc = np.zeros(K); cnt = np.zeros(K); hist = np.zeros(NB); bad = np.zeros(len(r_int)); n = np.zeros(len(r_int))
    _rlb_run(tr.w, u, u if u2 is None else u2, DCH, tr.ridx, j0 * STEP, r_int, STEP, tr.mu, float(os.environ.get('SCOPE_TQ', '2.0')), b, acc, cnt, hist, bad, n)
    return r_int, bad, n, hist, b


def evaluate_full_rlb(tr, r, j0, j1, lead_min, T_Q):
    r_int, bad, n, hist, _ = _sim(tr, r[j0:j1], j0, tr.u_eval, u2=tr.u_eval2)
    rr = r_int.astype(np.float64)
    ups = np.maximum(np.diff(np.concatenate([[rr[0]], rr])), 0)
    gpu_int = rr * STEP / 3600 + ups * (lead_min + STARTUP_MIN) / 60
    per_h = 3600 // STEP; H = len(rr) // per_h
    hg = gpu_int[:H * per_h].reshape(H, per_h).sum(1); hv = bad[:H * per_h].reshape(H, per_h).sum(1); hn = n[:H * per_h].reshape(H, per_h).sum(1)
    cum = np.cumsum(hist); p99 = float(np.searchsorted(cum, 0.99 * cum[-1]) * BW) if cum[-1] > 0 else 0.0
    return dict(gpu_h=float(gpu_int.sum()), viol=float(bad.sum()), nreq=float(n.sum()), p99=p99, ups=float(ups.sum()), hg=hg, hv=hv, hn=hn)


@njit(cache=True)
def _ystar_rlb(w, u, u2, dch, ridx, r0, step, mu, eps, tq, rmax):
    """Per interval: smallest replica count r >= r0[j] with <= eps of the interval's requests waiting > tq (from empty)."""
    J = r0.shape[0]; out = np.zeros(J, dtype=np.int64)
    b = np.zeros(rmax + 1); acc = np.zeros(rmax + 1); cnt = np.zeros(rmax + 1); hist = np.zeros(2)
    bad = np.zeros(1); nn = np.zeros(1); rr = np.zeros(1, dtype=np.int64)
    for j in range(J):
        if ridx[(j + 1) * step] == ridx[j * step]: continue
        lo = max(1, r0[j]); hi = lo
        while True:                                 # grow until the SLO holds, then bisect
            b[:] = 0.0; rr[0] = hi
            _rlb_run(w, u, u2, dch, ridx, j * step, rr, step, mu, tq, b[:hi + 1], acc, cnt, hist, bad, nn)
            if bad[0] <= eps * nn[0] or hi >= rmax: break
            lo = hi + 1; hi = min(rmax, int(hi * 1.25) + 1)
        while lo < hi:
            mid = (lo + hi) // 2
            b[:] = 0.0; rr[0] = mid
            _rlb_run(w, u, u2, dch, ridx, j * step, rr, step, mu, tq, b[:mid + 1], acc, cnt, hist, bad, nn)
            if bad[0] <= eps * nn[0]: hi = mid
            else: lo = mid + 1
        out[j] = hi
    return out


def ystar_rlb(tr, ys_pooled, eps=0.01):
    T_Q = float(os.environ.get('SCOPE_TQ', '2.0'))
    fp = f'sim/ystar_{"jsq2" if DCH == 2 else "rlb"}_{tr.name}_tq{T_Q:g}_eps{eps:g}_r{R_DEC:g}_l{os.environ.get("SCOPE_LNOM", "10")}.npy'
    if os.path.exists(fp): return np.load(fp)
    r0 = np.maximum(np.ceil(ys_pooled / (STEP * tr.mu)), 1).astype(np.int64)
    rmax = int(r0.max() * 4 + 10)
    rs = _ystar_rlb(tr.w, tr.u_cal, tr.u_cal2, DCH, tr.ridx, r0, STEP, tr.mu, eps, T_Q, rmax)
    v = np.where(rs > 0, (rs - 1 + 1e-6) * STEP * tr.mu, 0.0)        # replicas_from_bounds(v) == rs
    np.save(fp, v); return v


def bacc_policy_rlb(tr, q, k, v_target, T_Q, kp=0.05, ki=0.005, gamma=0.01, alpha0=0.1):
    """BACC (see sim_core_ext.bacc_policy) with its online violation feedback simulated under RLB."""
    o = tr.o; y = tr.y; n = len(o); qk = q[:, k, :]; q90 = qk[:, 8]; sig = np.maximum(qk[:, 8] - qk[:, 0], 1e-6 * y[tr.cal0:tr.te0].mean() + 1e-9)
    s = (y[o + k] - q90) / sig; W = tr.te0 - tr.cal0
    r = np.full(len(y), np.nan); a_t = alpha0; target = alpha0; integ = 0.0; used = 0.0; seen = 0.0; b = None
    for i in range(n):
        j = o[i] + k
        lo = max(0, i - k - W); hi = i - k
        c = np.quantile(s[lo:hi], 1 - min(max(a_t, 0.001), 0.5)) if hi - lo >= 20 else 0.0
        r[j] = max(1.0, np.ceil(max(q90[i] + c * sig[i], 0) / (STEP * tr.mu)))
        _, bad, nn, _, b = _sim(tr, r[j:j + 1], j, tr.u_eval, b, u2=tr.u_eval2); used += bad[0]; seen += nn[0]
        if i - k - 1 >= 0:
            jj = o[i - k - 1] + k
            if not np.isnan(r[jj]): a_t = a_t + gamma * (target - float(y[jj] > r[jj] * STEP * tr.mu))
        if seen > 0:
            err = (used / seen) / v_target - 1.0; integ = np.clip(integ + err, -50, 50)
            target = float(np.clip(alpha0 - kp * err - ki * integ, 0.001, 0.5))
    return r
