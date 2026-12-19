import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import numpy as np, pandas as pd, time, torch, warnings
warnings.filterwarnings('ignore'); torch.set_num_threads(paths.THREADS)
QL = np.round(np.arange(0.1, 1.0, 0.1), 1)  # 9 quantile levels
SPEC = {'1h': dict(H=24, step=24, m=24), '15min': dict(H=16, step=48, m=96), '5min': dict(H=12, step=144, m=288)}
TEST_DAYS, CAL_DAYS = 56, 14
PER_DAY = {'1h': 24, '15min': 96, '5min': 288}
CTX = 2048
FIT_ONCE = {'autoarima', 'autotheta'}
S = None
def series(uid):
    global S
    if S is None: S = pd.read_pickle('series/burstgpt_series.pkl')
    return S.loc[S.unique_id == uid, 'y'].to_numpy()
def origins(n, freq):
    sp = SPEC[freq]; start = n - (TEST_DAYS + CAL_DAYS) * PER_DAY[freq]
    return np.arange(start, n - sp['H'] + 1, sp['step'])
def is_test(n, freq, orig):
    return orig >= n - TEST_DAYS * PER_DAY[freq]
def contexts(y, orig, L=CTX):
    return [y[max(0, o - L):o].astype('float32') for o in orig]

# ---------- foundation models: return (n_orig, H, 9) quantiles ----------
_cache = {}
def _load(name):
    if name in _cache: return _cache[name]
    if name.startswith('chronos-bolt'):
        from chronos import BaseChronosPipeline
        m = BaseChronosPipeline.from_pretrained('amazon/' + name, device_map=paths.DEVICE)
    elif name == 'chronos-2':
        from chronos import Chronos2Pipeline
        m = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map=paths.DEVICE)
    elif name == 'timesfm-2.5':
        import timesfm
        m = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')
        m.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=128, normalize_inputs=True, use_continuous_quantile_head=True, fix_quantile_crossing=True))
    elif name == 'tirex':
        from tirex import load_model
        m = load_model('NX-AI/TiRex', device=paths.DEVICE)
    elif name == 'moirai-2.0-small':
        from uni2ts.model.moirai2 import Moirai2Module
        m = Moirai2Module.from_pretrained('Salesforce/moirai-2.0-R-small')
    _cache[name] = m; return m
def fm_forecast(name, ctxs, H, bs=32):
    m = _load(name); out = []
    for i in range(0, len(ctxs), bs):
        c = ctxs[i:i + bs]
        if name.startswith('chronos-bolt'):
            q, _ = m.predict_quantiles([torch.tensor(x) for x in c], prediction_length=H, quantile_levels=list(QL)); out.append(q.float().cpu().numpy())
        elif name == 'chronos-2':
            q, _ = m.predict_quantiles([torch.tensor(x)[None] for x in c], prediction_length=H, quantile_levels=list(QL)); out.append(np.stack([qq[0].float().cpu().numpy() for qq in q]))
        elif name == 'timesfm-2.5':
            _, q = m.forecast(horizon=H, inputs=c); out.append(np.asarray(q)[:, :, 1:10])
        elif name == 'tirex':
            q, _ = m.forecast(context=[torch.tensor(x) for x in c], prediction_length=H); out.append(q.float().cpu().numpy() if hasattr(q, 'cpu') else np.asarray(q))
        elif name == 'moirai-2.0-small':
            from uni2ts.model.moirai2 import Moirai2Forecast
            L = max(len(x) for x in c)
            f = Moirai2Forecast(module=m, prediction_length=H, context_length=L, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0)
            r = np.asarray(f.predict([x for x in c]))  # (b, 9, H)
            out.append(np.transpose(r, (0, 2, 1)))
    q = np.concatenate(out); q = np.sort(q, axis=-1)
    return np.maximum(q, 0)

# ---------- statistical baselines via statsforecast ----------
def sf_forecast(model_name, y, orig, H, m):
    from statsforecast.models import Naive, SeasonalNaive, AutoETS, AutoTheta, AutoARIMA, MSTL
    lv = [20, 40, 60, 80]
    mk = {'naive': lambda: Naive(), 'snaive': lambda: SeasonalNaive(season_length=m),
          'autoets': lambda: AutoETS(season_length=m if m <= 24 else 1),
          'autotheta': lambda: AutoTheta(season_length=m),
          'autoarima': lambda: AutoARIMA(season_length=m if m <= 24 else 1),
          'mstl': lambda: MSTL(season_length=[m, 7 * m] if m <= 24 else [m], trend_forecaster=AutoETS(model='ZZN'))}[model_name]
    res = []
    fitted = None
    if model_name in FIT_ONCE:  # fit once on pre-test context, then roll state forward
        fitted = mk().fit(y[max(0, orig[0] - CTX):orig[0]].astype('float64'))
    for o in orig:
        tr = y[max(0, o - CTX):o].astype('float64')
        f = fitted.forward(y=tr, h=H, level=lv) if fitted is not None else mk().forecast(y=tr, h=H, level=lv)
        cols = [f'lo-{l}' for l in lv[::-1]] + ['mean'] + [f'hi-{l}' for l in lv]
        res.append(np.stack([f[c] for c in cols], -1))
    return np.maximum(np.sort(np.stack(res), -1), 0)

# ---------- metrics ----------
def metrics(y, orig, H, m, q):
    Y = np.stack([y[o:o + H] for o in orig])                     # (n, H)
    med = q[..., 4]
    scale = np.array([np.mean(np.abs(y[m:o] - y[:o - m])) for o in orig])[:, None] + 1e-9
    mase = np.mean(np.abs(Y - med) / scale)
    wape = np.abs(Y - med).sum() / np.abs(Y).sum()
    ql = sum(2 * np.sum(np.maximum(a * (Y - q[..., i]), (a - 1) * (Y - q[..., i]))) for i, a in enumerate(QL)) / len(QL)
    wql = ql / np.abs(Y).sum()
    cov80 = np.mean((Y >= q[..., 0]) & (Y <= q[..., 8]))
    a = 0.2; msis = np.mean(((q[..., 8] - q[..., 0]) + 2 / a * (q[..., 0] - Y) * (Y < q[..., 0]) + 2 / a * (Y - q[..., 8]) * (Y > q[..., 8])) / scale)
    return dict(MASE=mase, WAPE=wape, WQL=wql, cov80=cov80, MSIS80=msis)
