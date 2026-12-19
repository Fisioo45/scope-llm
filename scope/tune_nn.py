# Baseline fairness: small grid tuned on the calibration window (segment A), then best config x 3 seeds on both segments.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, time, json, logging, itertools; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(paths.THREADS)
from lib import *
logging.disable(logging.WARNING)
GRPS = ['all_req', 'all_tok', 'GPT35_conv_req', 'GPT4_conv_req', 'GPT35_api_req', 'GPT4_api_req']
FREQ_PD = {'1h': 'h', '15min': '15min', '5min': '5min'}
OUT = 'results/fc_tuned'; os.makedirs(OUT, exist_ok=True)
def frame(seg, fr):
    S = pd.read_pickle('series/burstgpt_series.pkl')
    d = S[(S.seg == seg) & (S.freq == fr)].copy(); d['k'] = d.grp + '_' + d.target
    d = d[d.k.isin(GRPS)]; d['unique_id'] = d.seg + '_' + d.k + '_' + d.freq
    return d[['unique_id', 'ds', 'y']].reset_index(drop=True)
def grid(mn, fr):
    m = SPEC[fr]['m']; base = 168 if fr == '1h' else (2 * m if fr == '15min' else m)
    if mn == 'lgbm': return [dict(num_leaves=31, n_estimators=300), dict(num_leaves=63, n_estimators=800)]
    if mn in ('lstm', 'gru'): return [dict(hidden=64, max_steps=400, input_size=base), dict(hidden=128, max_steps=1000, input_size=base)]
    if mn == 'patchtst': return [dict(hidden=64, max_steps=400, input_size=base), dict(hidden=128, max_steps=1000, input_size=base)]
    return [dict(input_size=base, max_steps=400), dict(input_size=2 * base, max_steps=1000)]  # nhits, dlinear
def fit_cv(mn, cfg, dfc, n_win, fr, seed):
    sp = SPEC[fr]; H, step, m = sp['H'], sp['step'], sp['m']
    if mn == 'lgbm':
        import lightgbm as lgb
        from mlforecast import MLForecast
        from mlforecast.target_transforms import LocalStandardScaler
        QN = [f'{a:.1f}' for a in QL]
        mlf = MLForecast(models={q: lgb.LGBMRegressor(objective='quantile', alpha=float(q), n_estimators=cfg['n_estimators'], learning_rate=0.05, num_leaves=cfg['num_leaves'],
                                                       subsample=0.8, subsample_freq=1, random_state=seed, verbose=-1, n_jobs=1) for q in QN},
                         freq=FREQ_PD[fr], lags=[1, 2, 3, m, 2 * m] + ([7 * m] if fr == '1h' else []),
                         date_features=['hour', 'dayofweek'] if fr == '1h' else ['hour', 'minute', 'dayofweek'], target_transforms=[LocalStandardScaler()])
        cv = mlf.cross_validation(dfc, n_windows=n_win, h=H, step_size=step, refit=False); return cv, QN
    from neuralforecast import NeuralForecast
    from neuralforecast.models import LSTM, GRU, NHITS, PatchTST, DLinear
    from neuralforecast.losses.pytorch import MQLoss
    kw = dict(h=H, input_size=cfg['input_size'], loss=MQLoss(quantiles=list(QL)), max_steps=cfg['max_steps'], batch_size=32, scaler_type='robust', random_seed=seed,
              num_lr_decays=3, enable_progress_bar=False, enable_model_summary=False, logger=False, accelerator=('gpu' if paths.DEVICE == 'cuda' else 'cpu'))
    M = {'lstm': lambda: LSTM(encoder_hidden_size=cfg['hidden'], decoder_hidden_size=cfg['hidden'], **kw), 'gru': lambda: GRU(encoder_hidden_size=cfg['hidden'], decoder_hidden_size=cfg['hidden'], **kw),
         'nhits': lambda: NHITS(**kw), 'patchtst': lambda: PatchTST(hidden_size=cfg['hidden'], n_heads=4, **kw), 'dlinear': lambda: DLinear(**kw)}[mn]()
    cv = NeuralForecast(models=[M], freq=FREQ_PD[fr]).cross_validation(dfc, n_windows=n_win, step_size=step, refit=False)
    name = type(M).__name__; cols = [c for c in cv.columns if c.startswith(name) and c != name]
    return cv, cols
def to_q(cv, cols, uids, n_win, H):
    out = {}
    for u in uids:
        g = cv[cv.unique_id == u].sort_values(['cutoff', 'ds'])
        out[u] = np.sort(np.maximum(g[cols].to_numpy().reshape(n_win, H, len(cols)), 0), -1)
    return out
freqs = sys.argv[1].split(','); models = sys.argv[2].split(',')
best_fp = 'results/tuned_configs.json'
best = json.load(open(best_fp)) if os.path.exists(best_fp) else {}
for fr in freqs:
    sp = SPEC[fr]; H = sp['H']
    for mn in models:
        key = f'{mn}_{fr}'
        if key not in best and fr in ('5min', '15min'): best[key] = grid(mn, fr)[0]; json.dump(best, open(best_fp, 'w'), indent=1)  # 5-min: default config, seeds only
        if key not in best:  # tune on segment A calibration window
            df = frame('A', fr); n = df.groupby('unique_id').size().iloc[0]; o = origins(n, fr); cal = o[~is_test(n, fr, o)]
            dfc = df.groupby('unique_id', group_keys=False).apply(lambda g: g.iloc[:cal[-1] + H]); uids = df.unique_id.unique()
            scores = []
            for cfg in grid(mn, fr):
                t0 = time.time(); cv, cols = fit_cv(mn, cfg, dfc, len(cal), fr, 1); Q = to_q(cv, cols, uids, len(cal), H)
                w = np.mean([metrics(series(u), cal, H, sp['m'], Q[u])['WQL'] for u in uids]); scores.append((w, cfg))
                print(f'tune {key} {cfg} WQL={w:.4f} {time.time()-t0:.0f}s', flush=True)
            best[key] = min(scores, key=lambda x: x[0])[1]; json.dump(best, open(best_fp, 'w'), indent=1)
        cfg = best[key]
        for seg in ['A', 'B']:
            df = frame(seg, fr); n = df.groupby('unique_id').size().iloc[0]; o = origins(n, fr)
            dfc = df.groupby('unique_id', group_keys=False).apply(lambda g: g.iloc[:o[-1] + H]); uids = df.unique_id.unique()
            for seed in [1, 2, 3]:
                if all(os.path.exists(f'{OUT}/{u}__{mn}-s{seed}.npz') for u in uids): continue
                t0 = time.time(); cv, cols = fit_cv(mn, cfg, dfc, len(o), fr, seed); Q = to_q(cv, cols, uids, len(o), H)
                for u in uids: np.savez_compressed(f'{OUT}/{u}__{mn}-s{seed}.npz', q=Q[u].astype('float32'), orig=o, sec=(time.time() - t0) / len(uids))
                print(f'final {key} {seg} seed{seed} {time.time()-t0:.0f}s', flush=True)
