# Fine-tuned Chronos-2 (full and LoRA) on the pre-calibration part of all 12 BurstGPT series per frequency; same evaluation origins.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch; torch.set_num_threads(paths.THREADS)
from lib import *
from chronos import Chronos2Pipeline
GRPS = ['all_req', 'all_tok', 'GPT35_conv_req', 'GPT4_conv_req', 'GPT35_api_req', 'GPT4_api_req']
OUT = 'results/fc'
for fr in sys.argv[1].split(','):
    H = SPEC[fr]['H']; uids = [f'{s}_{g}_{fr}' for s in 'AB' for g in GRPS]
    train = []
    for u in uids:
        y = series(u); o = origins(len(y), fr); train.append(y[:o[0]].astype('float32'))   # strictly before calibration+test
    base = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map=paths.DEVICE)
    for mode, lr, steps in ([('lora', 1e-4, 150), ('full', 1e-5, 150)] if fr == '1h' else [('lora', 1e-4, 150)]):
        mn = f'chronos-2-ft-{mode}'
        if all(os.path.exists(f'{OUT}/{u}__{mn}.npz') for u in uids): continue
        t0 = time.time()
        ft = base.fit(train, prediction_length=H, finetune_mode=mode, learning_rate=lr, num_steps=steps, batch_size=8, context_length=256,
                      output_dir=f'results/ft_{mode}_{fr}', remove_printer_callback=True, report_to='none', save_strategy='no', dataloader_num_workers=0)
        ttrain = time.time() - t0
        for u in uids:
            y = series(u); o = origins(len(y), fr); t1 = time.time()
            q, _ = ft.predict_quantiles([torch.tensor(x)[None] for x in contexts(y, o)], prediction_length=H, quantile_levels=list(QL))
            q = np.maximum(np.sort(np.stack([qq[0].float().cpu().numpy() for qq in q]), -1), 0)
            np.savez_compressed(f'{OUT}/{u}__{mn}.npz', q=q.astype('float32'), orig=o, sec=time.time() - t1, train_sec=ttrain)
        print(fr, mn, f'train {ttrain:.0f}s total {time.time()-t0:.0f}s', flush=True)
