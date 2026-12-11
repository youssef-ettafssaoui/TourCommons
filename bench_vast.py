"""Benchmark a rented GPU on the real TourCommons workload, then project the full plan.

For each number of Ollama parallel slots (--parallel) and each number of replications run at once
(--workers), the script runs C5-C8 for a few simulated days with qwen2.5:7b, measures the wall time and the
number of successful LLM calls, and projects the duration and cost of the full plan
(8 conditions x 30 replications x 365 days = 2,222,850 hotel calls). Run it from the TourCommons folder:

    /workspace/tcenv/bin/python bench_vast.py bench1 --price 0.40

Each setting writes to its own folder; use a new output name for a new benchmark. --no-restart keeps the
running server (tests, or a server you started yourself); --parallel is then only a label.
"""
import argparse, json, math, subprocess, sys, time, urllib.request
from pathlib import Path
import pandas as pd

FULL_PLAN_CALLS = 2_222_850


def call(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as f: return json.load(f)


def warmup(url, model, numctx):
    """Load the model with the context used by the campaign, so no setting pays the loading time."""
    call(url, {'model': model, 'stream': False, 'keep_alive': -1,
               'messages': [{'role': 'system', 'content': 'Reply briefly.'}, {'role': 'user', 'content': 'Reply OK.'}],
               'options': {'num_ctx': numctx, 'num_predict': 8, 'temperature': 0}})


def gpu_memory():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, check=True).stdout.split(',')
        return f'{int(out[0])}/{int(out[1])} MiB'
    except Exception:
        return ''


def context_flag(py):
    help_text = subprocess.run([py, 'campaign.py', '--help'], capture_output=True, text=True).stdout
    return '--numctx' if '--numctx' in help_text else '--num-ctx'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--parallel', type=int, nargs='+', default=[8, 16, 32])
    p.add_argument('--workers', type=int, nargs='+', default=[2, 4, 8])
    p.add_argument('--days', type=int, default=2)
    p.add_argument('--price', type=float, required=True, help='instance price in dollars per hour')
    p.add_argument('--model', default='qwen2.5:7b')
    p.add_argument('--url', default='http://127.0.0.1:11434/api/chat')
    p.add_argument('--numctx', type=int, default=4096)
    p.add_argument('--calls', type=int, default=FULL_PLAN_CALLS, help='hotel calls of the plan to project')
    p.add_argument('--no-restart', action='store_true')
    a = p.parse_args(argv)
    if a.out.exists(): p.error(f'{a.out} exists: choose a new folder name')
    a.out.mkdir(parents=True)
    py = sys.executable
    ctx = context_flag(py)
    rows = []
    for P in a.parallel:
        if not a.no_restart:
            subprocess.run(['bash', 'ollama_start.sh', str(P)], check=True)
        warmup(a.url, a.model, a.numctx)
        for W in a.workers:
            reps = max(1, math.ceil(W / 4))          # at least one replication per worker (4 conditions)
            folder = a.out / f'P{P}_W{W}'
            cmd = [py, 'campaign.py', str(folder), '--model', a.model, '--url', a.url, '--arms', 'C5', 'C6', 'C7', 'C8',
                   '--days', str(a.days), '--reps', str(reps), '--workers', str(W), '--concurrency', '21',
                   ctx, str(a.numctx), '--seed', '8042']
            print(f'\n== {P} slots, {W} replications at once', flush=True)
            t0 = time.perf_counter()
            subprocess.run(cmd, check=True)
            wall = time.perf_counter() - t0
            calls = pd.concat([pd.read_csv(f) for f in folder.glob('*/calls.csv.gz')])
            ok = int((calls.status == 'success').sum())
            rate = ok / wall
            days = a.calls / rate / 86400
            rows.append(dict(parallel=P, workers=W, replications=4 * reps, seconds=round(wall, 1), calls=ok,
                             retries=int((calls.attempt > 1).sum()), calls_per_s=round(rate, 3),
                             max_prompt_tokens=int(calls.prompt_tokens.max()),
                             full_plan_days=round(days, 1), full_plan_cost_usd=round(days * 24 * a.price),
                             gpu_memory=gpu_memory()))
            pd.DataFrame(rows).to_csv(a.out / 'bench.csv', index=False)
            print(pd.DataFrame(rows).to_string(index=False), flush=True)
    df = pd.DataFrame(rows).sort_values('calls_per_s', ascending=False)
    best = df.iloc[0]
    print('\nRéglage le plus rapide :', f"{int(best.parallel)} requêtes parallèles, {int(best.workers)} réplications à la fois,",
          f"{best.calls_per_s} appels/s, plan complet ≈ {best.full_plan_days} jours, ≈ {best.full_plan_cost_usd} $")
    print('Commande, dans tmux :', f'bash run_full.sh {int(best.parallel)} {int(best.workers)}')
    if (df.retries > 0).any(): print('ATTENTION : des appels ont été répétés, regardez la colonne retries.')


if __name__ == '__main__':
    main()
