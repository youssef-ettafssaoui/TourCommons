"""Immutable plans and resumable, independently checksummed replication directories. TourCommons 7.0.

Parallel execution [V7-P]:
  --workers N      replications (arm x rep) run in N processes at once. Each one writes to its own
                   .partial directory, renamed only when complete, so a stopped campaign resumes as in 6.2.
                   Execution setting only: it is not part of the locked plan and does not change results.
  --concurrency K  at most K simultaneous LLM calls inside one replication (stewards, negotiations and
                   decisions of a day). Locked in the plan: Ollama may batch parallel requests, which can change
                   generated text slightly even with fixed seeds. Up to workers x concurrency requests reach
                   Ollama at once: set OLLAMA_NUM_PARALLEL accordingly (see README).
"""
import argparse, asyncio, json, hashlib, platform, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
import network as n

FILES = ('hotels', 'markets', 'flows', 'audits', 'calls', 'messages', 'pacts')
EMPTY = dict(audits=['id', 'dest', 'day', 'kind', 'mode', 'source', 'due', 'B', 'magnitude', 'prob', 'u', 'detected',
                     'in_horizon', 'seq'],
             messages=['day', 'dest', 'sender', 'channel', 'to', 'text', 'structured', *n.col.CODES, 'price', 'advice_price'],
             pacts=['day', 'dest', 'proposer', 'source', 'channel', 'members', 'price', 'auditable', 'proposer_price',
                    'member_prices', 'adherence'],
             calls=['call_id', 'actor_id', 'call_type', 'day', 'attempt', 'status', 'latency_ms', 'prompt_tokens',
                    'schema_coercion_count'])
EXECUTION_ONLY = ('out', 'workers')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def code():
    return {s: sha(Path(__file__).with_name(s)) for s in
            ['sim_v5_5.py', 'network.py', 'detection.py', 'collusion.py', 'campaign.py', 'analysis.py', 'quality.py', 'signals.py']}


def validate(path, plan, c, r):
    sig = json.loads((path / 'complete.json').read_text())
    if sig['id'] != [c, r] or sig['plan'] != sha(path.parent / 'plan.json'): raise ValueError(path)
    if set(sig['files']) != set(FILES): raise ValueError(path)
    for name, digest in sig['files'].items():
        if sha(path / (name + '.csv.gz')) != digest: raise ValueError(f'Changed {path}/{name}')


def load(out):
    plan = json.loads((out / 'plan.json').read_text())
    if plan['code'] != code(): raise ValueError('Different code version')
    return plan


def config(o, seed=None):
    """Simulation configuration of a plan's options."""
    return n.Config(T=o['days'], use_llm=bool(o['model']), ollama_model=o['model'], ollama_url=o['url'],
                    volume_detect_lag=o['lag'], lambda_b=.02 * o['ratio'], collapse_retention=o['retention'],
                    tau_dest=o['tau'], overflow_rate=o['overflow'], delta=o['regen'], eco_background_load=o['load'],
                    eco_noise_sd=o['noise'], amplitude=o['amplitude'], price_detect_eps=10, think=False, num_ctx=o["num_ctx"],
                    native_demand_retention=o['native'], capacity_weight_power=o['capw'], room_ratio=o['rooms'],
                    coalition_mode=o['coalition_mode'],coalition_penalties=o['coalition_penalties'], signal_basis=o['signal_basis'], detection_mode=o['detection'], audit_scale=o['audit'], nl_pacts=bool(o['nlpacts']),
                    pact_days=o['pactdays'], llm_concurrency=o['concurrency'],
                    seed=o['seed'] if seed is None else seed)


def write(work, frames, lock, c, r):
    files = {}
    for k in FILES:
        rows = frames.get(k, [])
        table = pd.DataFrame(rows) if rows else pd.DataFrame(columns=EMPTY.get(k, ['id', 'kind', 'detected', 'in_horizon']))
        p = work / (k + '.csv.gz')
        table.to_csv(p, index=False, compression={'method': 'gzip', 'compresslevel': 2, 'mtime': 0})
        files[k] = sha(p)
    (work / 'complete.json').write_text(json.dumps(dict(id=[c, r], plan=sha(lock), files=files)))


def replicate(out, o, model, c, r):
    """Run one replication into <arm>-<rep>.partial, then rename it. Safe to call in a worker process."""
    out = Path(out); lock = out / 'plan.json'
    target = out / f'{c}-{r:03}'
    cfg = config(o, o['seed'] + 100 * r)
    work = out / (target.name + '.partial')
    work.mkdir(exist_ok=True)
    if o['model'] and n.old.probe_ollama(cfg)['digest'] != model['digest']: raise ValueError('Model changed')
    print(target, flush=True)
    previous = work / 'failed_attempts.jsonl'
    if previous.exists():
        previous.rename(out / f'{target.name}-failed-{time.time_ns()}.jsonl')
    started = time.perf_counter()
    frames = asyncio.run(n.run(cfg, c, model, work, o['rate'], o['discount']))
    if o['model'] and n.old.probe_ollama(cfg)['digest'] != model['digest']: raise ValueError('Model changed')
    if o['model']:
        (work/'runtime.json').write_text(json.dumps(dict(seconds=time.perf_counter()-started,workers=o['workers'])))
    write(work, frames, lock, c, r)
    work.rename(target)
    return target.name


def start(a):
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    opts = {k: v for k, v in vars(a).items() if k not in EXECUTION_ONLY}
    if a.model: opts["workers"]=a.workers
    probe = config(opts)
    model = n.old.probe_ollama(probe) if a.model else {}
    if a.model and not model.get('digest'): raise ValueError('Missing model digest')
    plan = dict(version=n.VERSION, options=opts, code=code(), model=model, python=platform.python_version(),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                cities={k: n.asdict(v) for k, v in n.cities(a.rooms).items()})
    lock = out / 'plan.json'
    data = json.dumps(plan, indent=2, ensure_ascii=False, allow_nan=False)
    if not lock.exists(): lock.write_text(data)
    if lock.read_text() != data: raise ValueError('Changed plan or model. Use a new output directory.')
    todo = []
    for r in range(1, a.reps + 1):
        for c in a.arms:
            target = out / f'{c}-{r:03}'
            if target.exists(): validate(target, plan, c, r)
            else: todo.append((c, r))
    if a.workers <= 1 or len(todo) <= 1:
        for c, r in todo: replicate(out, opts, model, c, r)
        return
    with ProcessPoolExecutor(max_workers=min(a.workers, len(todo))) as pool:
        futures = {pool.submit(replicate, str(out), opts, model, c, r): (c, r) for c, r in todo}
        try:
            for f in as_completed(futures): f.result()
        except BaseException:
            for f in futures: f.cancel()
            raise


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--arms', nargs='+', choices=n.ARMS, default=n.ARMS[:8])
    p.add_argument('--model', default='')
    p.add_argument('--url', default='http://localhost:11434/api/chat')
    p.add_argument('--num-ctx',type=int,default=16384)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--coalition-mode',choices=['messages','strict','off','all'],default='messages')
    group.add_argument('--coalition-penalties',action='store_true',help='Legacy alias for all')
    p.add_argument('--signal-basis',choices=['declared','realised'],default='declared')
    p.add_argument('--detection', choices=['prob', 'v62'], default='prob')
    for k, v in dict(days=7, reps=1, seed=42, lag=3, ratio=7.5, rate=1., discount=.3, retention=.7, tau=1.5,
                     overflow=.25, regen=2., load=1.25, noise=.6, amplitude=.5, native=.8, capw=1., rooms=1.3,
                     audit=1., nlpacts=1, pactdays=3, concurrency=4, workers=1).items():
        p.add_argument('--' + k, type=type(v), default=v)
    return p


def main():
    p = parser()
    a = p.parse_args()
    if (a.num_ctx<2048 or min(a.days, a.reps, a.lag, a.tau, a.concurrency, a.workers, a.pactdays) <= 0 or not 0 <= a.discount <= .4
            or not 0 <= a.retention <= 1 or not 0 <= a.overflow <= 1 or not 0 <= a.amplitude <= 1
            or not 0 <= a.native <= 1 or a.rooms < 1 or a.nlpacts not in (0, 1)
            or min(a.rate, a.ratio, a.noise, a.regen, a.load, a.audit, a.capw) < 0
            or len(set(a.arms)) != len(a.arms)): p.error('Invalid design')
    start(a)


if __name__ == '__main__': main()
