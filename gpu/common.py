"""Shared helpers for the vLLM validation on a single GPU (e.g., RTX 4060 8 GB).
The server is started separately, e.g. (WSL2/Linux):
  vllm serve Qwen/Qwen2.5-1.5B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000 --no-enable-prefix-caching
Requests are sent with token-id prompts of exact length and ignore_eos so that each request reproduces the
trace's context and output length."""
import asyncio, json, time, aiohttp, numpy as np
URL = 'http://localhost:8000/v1/completions'

_RNG = np.random.default_rng()

async def one_request(session, url, model, n_ctx, n_gen, tok_id=None):
    """Streams one completion; returns (t_send, ttft, e2e, n_out).
    Prompt = n_ctx random token ids, different for every request, so that vLLM's prefix cache cannot reuse earlier
    prompts (the trace work model counts uncached context only). Start the server with --no-enable-prefix-caching too."""
    n = max(1, int(n_ctx))
    prompt = [int(tok_id)] * n if tok_id is not None else _RNG.integers(1000, 30000, n).tolist()
    body = {'model': model, 'prompt': prompt, 'max_tokens': max(1, int(n_gen)), 'temperature': 0.0,
            'stream': True, 'ignore_eos': True}
    t0 = time.perf_counter(); ttft = None; n_out = 0
    try:
        async with session.post(url, json=body) as resp:
            async for raw in resp.content:
                line = raw.decode('utf-8', 'ignore').strip()
                if not line.startswith('data:'): continue
                data = line[5:].strip()
                if data == '[DONE]': break
                if ttft is None: ttft = time.perf_counter() - t0
                n_out += 1
    except Exception as e:  # keep the run going; failed requests are recorded with nan
        return t0, float('nan'), float('nan'), -1
    return t0, ttft if ttft is not None else float('nan'), time.perf_counter() - t0, n_out

async def get_model(url_base='http://localhost:8000'):
    async with aiohttp.ClientSession() as s:
        async with s.get(url_base + '/v1/models') as r:
            return (await r.json())['data'][0]['id']
