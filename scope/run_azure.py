# External validation on Azure LLM inference trace 2024 (1 week). Test = last 3 days, calibration = 1 day before.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
from lib import *
AZ = pd.concat([pd.read_pickle('series/azure_series.pkl'), pd.read_pickle('series/ghcp_series.pkl'), pd.read_pickle('series/lmm_series.pkl')], ignore_index=True)
SP = {'5min': dict(H=12, step=12, m=288), '15min': dict(H=16, step=4, m=96)}
PD = {'5min': 288, '15min': 96}
def az_origins(n, fr): return np.arange(n - 4 * PD[fr], n - SP[fr]['H'] + 1, SP[fr]['step'])
def az_test(n, fr, o): return o >= n - 3 * PD[fr]
FMS = ['chronos-bolt-small', 'chronos-bolt-base', 'chronos-2', 'timesfm-2.5', 'tirex', 'moirai-2.0-small']
STATS = ['naive', 'snaive', 'autoets', 'autotheta', 'mstl', 'autoarima']
os.makedirs('results/fc_az', exist_ok=True)
if __name__ == '__main__':
    for uid in sorted(AZ.unique_id.unique()):
        fr = uid.split('_')[-1]; y = AZ.loc[AZ.unique_id == uid, 'y'].to_numpy(); o = az_origins(len(y), fr); H, m = SP[fr]['H'], SP[fr]['m']
        for mn in FMS + STATS:
            fp = f'results/fc_az/{uid}__{mn}.npz'
            if os.path.exists(fp): continue
            t0 = time.time()
            try:
                q = sf_forecast(mn, y, o, H, m) if mn in STATS else fm_forecast(mn, contexts(y, o), H)
            except Exception as e:
                print('FAIL', uid, mn, repr(e)[:150], flush=True); continue
            np.savez_compressed(fp, q=q.astype('float32'), orig=o, sec=time.time() - t0)
            print(uid, mn, f'{time.time()-t0:.1f}s', flush=True)
