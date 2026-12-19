# Stream each day's archive: keep per-LLM-call (t seconds since 2026-06-01, prompt, completion, cached, model id), delete archive.
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import paths  # noqa: E402
import tarfile, gzip, orjson, numpy as np, os, subprocess, datetime as dt
B = 'raw_ghcp'; T0 = dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc)
for day in range(1, 8):
    out = f'{B}/calls_d{day:02d}.npz'
    if os.path.exists(out): continue
    fn = f'{B}/date.2026-06-{day:02d}.tar.gz'
    if not os.path.exists(fn):
        subprocess.run(['curl', '-sL', '-o', fn, f'https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/date.2026-06-{day:02d}.tar.gz'], check=True)
    t, p, c, k, m = [], [], [], [], []; models = {}
    with tarfile.open(fn, 'r:gz') as tf:
        for mem in tf:
            if not mem.name.endswith('.jsonl.gz'): continue
            with gzip.open(tf.extractfile(mem)) as g:
                for line in g:
                    s = orjson.loads(line)
                    for tu in s.get('turns') or []:
                        for lc in tu.get('llm_calls') or []:
                            ts = lc.get('timestamp'); tok = lc.get('tokens') or {}
                            if not ts: continue
                            x = dt.datetime.fromisoformat(ts[:26] + '+00:00') if len(ts) > 26 else dt.datetime.fromisoformat(ts.replace('Z', '+00:00'))
                            t.append((x - T0).total_seconds()); p.append(tok.get('prompt') or 0); c.append(tok.get('completion') or 0); k.append(tok.get('cached') or 0)
                            m.append(models.setdefault(lc.get('model'), len(models)))
    np.savez_compressed(out, t=np.array(t), prompt=np.array(p, dtype='int64'), completion=np.array(c, dtype='int64'), cached=np.array(k, dtype='int64'), model=np.array(m, dtype='int16'))
    os.remove(fn); print(day, len(t), models, flush=True)
