"""Step 1 (GPU): measure the replica's service rates.
  - prefill rate P (prompt tokens/s): TTFT of single requests at several prompt lengths (low load, 1 output token)
  - decode rate D (output tokens/s, aggregate at saturation): many concurrent requests with short prompts
Writes gpu_profile.json with P, D, R_DEC = P / D (decode cost in prefill-equivalent tokens) and mu (work tokens/s).
Usage: python profile_vllm.py [--max-len 8192] [--url http://localhost:8000]"""
import argparse, asyncio, json, time, aiohttp, numpy as np
from common import one_request, get_model
ap = argparse.ArgumentParser(); ap.add_argument('--url', default='http://localhost:8000'); ap.add_argument('--max-len', type=int, default=8192)
ap.add_argument('--out', default='gpu_profile.json'); ap.add_argument('--decode-ctx', type=int, default=128, help='prompt length of the decode-throughput requests')
ap.add_argument('--decode-only', action='store_true', help='skip the prefill curve (long-context decode check)'); a = ap.parse_args()

async def main():
    model = await get_model(a.url); url = a.url + '/v1/completions'
    conn = aiohttp.TCPConnector(limit=512); timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        await one_request(s, url, model, 64, 8)                                  # warm-up
        pre = []
        for L in ([] if a.decode_only else [256, 512, 1024, 2048, 4096, min(6144, a.max_len - 64)]):
            t = [(await one_request(s, url, model, L, 1))[1] for _ in range(5)]
            pre.append((L, float(np.median(t)))); print('prefill', L, 'tokens TTFT', round(pre[-1][1], 4), 's', flush=True)
        Ls = np.array([p[0] for p in pre]); Ts = np.array([p[1] for p in pre]); slope, icpt = np.polyfit(Ls, Ts, 1) if pre else (np.nan, np.nan)
        P = 1.0 / slope
        dec = []
        for conc in [8, 32, 64, 128]:
            t0 = time.perf_counter(); res = await asyncio.gather(*[one_request(s, url, model, a.decode_ctx, 256) for _ in range(conc)])
            el = time.perf_counter() - t0; toks = sum(max(r[3], 0) for r in res); dec.append((conc, toks / el))
            print('decode concurrency', conc, 'aggregate', round(dec[-1][1], 1), 'tok/s', flush=True)
        D = max(d[1] for d in dec)
    prof = dict(model=model, prefill_tok_s=P, ttft_intercept_s=icpt, decode_tok_s=D, R_DEC=P / D, mu_work_tok_s=P,
                prefill_curve=pre, decode_curve=dec)
    json.dump(prof, open(a.out, 'w'), indent=1); print(json.dumps({k: v for k, v in prof.items() if 'curve' not in k}, indent=1))
asyncio.run(main())
