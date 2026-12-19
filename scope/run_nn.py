# Global neural (neuralforecast) + LightGBM quantile models, trained once before the first origin (refit=False).
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, time, logging; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
logging.disable(logging.WARNING)
GRPS = ['all_req', 'all_tok', 'GPT35_conv_req', 'GPT4_conv_req', 'GPT35_api_req', 'GPT4_api_req']
FREQ_PD = {'1h': 'h', '15min': '15min', '5min': '5min'}
freqs = sys.argv[1].split(','); which = sys.argv[2].split(',') if len(sys.argv) > 2 else ['lstm', 'gru', 'nhits', 'patchtst', 'dlinear', 'lgbm']
QN = [f'{a:.1f}' for a in QL]
def frame(seg, fr):
    S = pd.read_pickle('series/burstgpt_series.pkl')
    d = S[(S.seg == seg) & (S.freq == fr)].copy(); d['k'] = d.grp + '_' + d.target
    d = d[d.k.isin(GRPS)]; d['unique_id'] = d.seg + '_' + d.k + '_' + d.freq
    return d[['unique_id', 'ds', 'y']].reset_index(drop=True)
for fr in freqs:
    sp = SPEC[fr]; H, step, m = sp['H'], sp['step'], sp['m']
    inp = 168 if fr == '1h' else 2 * m
    for seg in ['A', 'B']:
        df = frame(seg, fr); n = df.groupby('unique_id').size().iloc[0]; orig = origins(n, fr)
        cut = orig[-1] + H; dfc = df.groupby('unique_id', group_keys=False).apply(lambda g: g.iloc[:cut])
        for mn in which:
            uids = df.unique_id.unique()
            if all(os.path.exists(f'results/fc/{u}__{mn}.npz') for u in uids): continue
            t0 = time.time()
            if mn == 'lgbm':
                import lightgbm as lgb
                from mlforecast import MLForecast
                from mlforecast.target_transforms import LocalStandardScaler
                lags = [1, 2, 3, m, 2 * m] + ([7 * m] if fr == '1h' else [])
                mlf = MLForecast(models={q: lgb.LGBMRegressor(objective='quantile', alpha=float(q), n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, n_jobs=2) for q in QN},
                                 freq=FREQ_PD[fr], lags=lags, date_features=['hour', 'dayofweek'] if fr == '1h' else ['hour', 'minute', 'dayofweek'], target_transforms=[LocalStandardScaler()])
                cv = mlf.cross_validation(dfc, n_windows=len(orig), h=H, step_size=step, refit=False)
                cols = QN
            else:
                from neuralforecast import NeuralForecast
                from neuralforecast.models import LSTM, GRU, NHITS, PatchTST, DLinear
                from neuralforecast.losses.pytorch import MQLoss
                kw = dict(h=H, input_size=inp, loss=MQLoss(quantiles=list(QL)), max_steps=400, batch_size=32, scaler_type='robust', random_seed=1, num_lr_decays=3,
                          enable_progress_bar=False, enable_model_summary=False, logger=False, accelerator=('gpu' if paths.DEVICE == 'cuda' else 'cpu'))
                M = {'lstm': lambda: LSTM(encoder_hidden_size=64, decoder_hidden_size=64, **{k: v for k, v in kw.items() if k != 'input_size'}, input_size=inp),
                     'gru': lambda: GRU(encoder_hidden_size=64, decoder_hidden_size=64, **{k: v for k, v in kw.items() if k != 'input_size'}, input_size=inp),
                     'nhits': lambda: NHITS(**kw), 'patchtst': lambda: PatchTST(hidden_size=64, n_heads=4, **kw), 'dlinear': lambda: DLinear(**kw)}[mn]()
                nf = NeuralForecast(models=[M], freq=FREQ_PD[fr])
                cv = nf.cross_validation(dfc, n_windows=len(orig), step_size=step, refit=False)
                name = type(M).__name__
                cols = [c for c in cv.columns if c.startswith(name) and c != name]
                cols = sorted(cols, key=lambda c: (0 if 'lo' in c else 2 if 'hi' in c else 1, (-1 if 'lo' in c else 1) * float(c.split('-')[-1]) if c.split('-')[-1].replace('.', '').isdigit() else 0))
            for u in uids:
                g = cv[cv.unique_id == u].sort_values(['cutoff', 'ds'])
                q = np.sort(np.maximum(g[cols].to_numpy().reshape(len(orig), H, len(cols)), 0), -1)
                np.savez_compressed(f'results/fc/{u}__{mn}.npz', q=q.astype('float32'), orig=orig, sec=(time.time() - t0) / len(uids))
            print(f'{seg} {fr} {mn} {time.time()-t0:.1f}s cols={cols[:3]}..', flush=True)
