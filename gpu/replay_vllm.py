"""Step 2 (GPU): replay one replica's share of a trace window against the local vLLM server for each policy schedule.
Under random load balancing over r_j replicas a single replica receives each request with probability 1/r_j. The trace is
mapped onto the real GPU by matching capacities: f_j = mu_gpu / (mu_trace(R) * r_j) copies per request (thinning if < 1).
Usage: python replay_vllm.py ../results/replay_Z_code_L15_s6.npz --policy scope_chronos2 [--max-ctx 6000 --max-gen 1024]"""
import argparse, asyncio, json, time, aiohttp, numpy as np, pandas as pd
from common import one_request, get_model
ap = argparse.ArgumentParser(); ap.add_argument('package'); ap.add_argument('--policy', required=True); ap.add_argument('--profile', default='gpu_profile.json')
ap.add_argument('--url', default='http://localhost:8000'); ap.add_argument('--max-ctx', type=int, default=6000); ap.add_argument('--max-gen', type=int, default=1024)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default=None); ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--max-seconds', type=float, default=None); ap.add_argument('--match-load', action='store_true', help='scale copies so that truncation (--max-ctx/--max-gen) does not lower the offered work'); a = ap.parse_args()
z = np.load(a.package); prof = json.load(open(a.profile)); R = prof['R_DEC']; mu_gpu = prof['mu_work_tok_s']
mu_trace = (float(z['cal_ctx_rate']) + R * float(z['cal_gen_rate'])) / float(z['l_nom'])
r = z[f'r_{a.policy}']; step = int(z['step']); rng = np.random.default_rng(a.seed)
t, ctx, gen = z['t'], np.minimum(z['ctx'], a.max_ctx), np.clip(z['gen'], 1, a.max_gen)
jj = (t // step).astype(int); f = mu_gpu / (mu_trace * r[jj])
if a.match_load:
    rho = float((ctx + R * gen).sum() / (z['ctx'] + R * np.maximum(z['gen'], 1)).sum()); f = f / rho
    print(f'match-load: truncation keeps {rho:.3f} of the work; copies scaled by {1 / rho:.2f}', flush=True)
copies = np.floor(f).astype(int) + (rng.random(len(f)) < (f - np.floor(f)))
idx = np.repeat(np.arange(len(t)), copies); jit = rng.random(len(idx)) * 0.0
plan = pd.DataFrame({'t': t[idx] + jit, 'ctx': ctx[idx], 'gen': gen[idx], 'j': jj[idx]}).sort_values('t').reset_index(drop=True)
if a.max_seconds: plan = plan[plan.t < a.max_seconds].reset_index(drop=True)
print(f'policy={a.policy} mu_gpu={mu_gpu:.0f} mu_trace={mu_trace:.0f} requests in window={len(t)} replayed={len(plan)} '
      f'offered work/s={((plan.ctx + R * plan.gen).sum() / max(plan.t.max() if len(plan) else 1, 1)):.0f} (GPU capacity {mu_gpu:.0f})', flush=True)
if a.dry_run: raise SystemExit
async def main():
    model = await get_model(a.url); url = a.url + '/v1/completions'
    conn = aiohttp.TCPConnector(limit=0); timeout = aiohttp.ClientTimeout(total=7200)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        start = time.perf_counter(); tasks = []
        for row in plan.itertuples():
            delay = row.t - (time.perf_counter() - start)
            if delay > 0: await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one_request(s, url, model, row.ctx, row.gen)))
        res = await asyncio.gather(*tasks)
    plan['t_send'] = [x[0] for x in res]; plan['ttft'] = [x[1] for x in res]; plan['e2e'] = [x[2] for x in res]; plan['n_out'] = [x[3] for x in res]
    plan['t_send'] -= plan.t_send.min()
    out = a.out or a.package.replace('.npz', f'_{a.policy}_gpu.csv'); plan.to_csv(out, index=False); print('saved', out)
asyncio.run(main())
