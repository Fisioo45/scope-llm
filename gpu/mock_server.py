"""Tiny OpenAI-compatible streaming server that imitates one replica (FIFO prefill at P tok/s, decode at D tok/s shared).
Only for testing the client scripts without a GPU:  python mock_server.py --port 8000"""
import argparse, asyncio, json, time
from aiohttp import web
ap = argparse.ArgumentParser(); ap.add_argument('--port', type=int, default=8000); ap.add_argument('--P', type=float, default=20000); ap.add_argument('--D', type=float, default=2000)
a = ap.parse_args(); state = {'busy_until': 0.0, 'active': 0}
async def models(req): return web.json_response({'data': [{'id': 'mock-model'}]})
async def completions(req):
    body = await req.json(); n_ctx = len(body['prompt']) if isinstance(body['prompt'], list) else 100; n_gen = int(body.get('max_tokens', 16))
    now = time.perf_counter(); start = max(now, state['busy_until']); state['busy_until'] = start + n_ctx / a.P
    resp = web.StreamResponse(); resp.content_type = 'text/event-stream'; await resp.prepare(req)
    await asyncio.sleep(state['busy_until'] - now); state['active'] += 1
    try:
        for _ in range(n_gen):
            await resp.write(f'data: {json.dumps({"choices": [{"text": "x"}]})}\n\n'.encode())
            await asyncio.sleep(max(state['active'], 1) / a.D)
    finally: state['active'] -= 1
    await resp.write(b'data: [DONE]\n\n'); return resp
app = web.Application(); app.add_routes([web.get('/v1/models', models), web.post('/v1/completions', completions)]); web.run_app(app, port=a.port, print=None)
