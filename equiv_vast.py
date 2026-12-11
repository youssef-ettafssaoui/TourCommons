"""Section 6 of the protocol: does the parallel setting change agent behaviour on the rented GPU?

Runs C8 for a few simulated days on technical seeds disjoint from the main plan, once in serial mode (1 Ollama
slot, 1 replication at a time, 1 call at a time) and once with the campaign setting (P slots, W replications,
21 calls), in two rounds with alternated order: serial, parallel, then parallel, serial. Each seed gives a pair
of runs per round. The script reports, per metric, the mean paired difference parallel - serial over the seeds
with a 95% bootstrap interval and a sign-flip p-value (Holm-corrected over metrics), and the same difference
between the two serial rounds and between the two parallel rounds, as a reference for run-to-run variation.

    /workspace/tcenv/bin/python equiv_vast.py equiv1 --parallel 16 --workers 4

A difference that is systematic (same sign over seeds, larger than the run-to-run reference) argues for the
serial mode or for reporting the setting as a sensitivity factor. No difference with 8 seeds is not proof of
equivalence: report the intervals. Choose the setting before the campaign, never after seeing C8 - C7.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

FIELDS = ['price', 'volume', 'displayed_price', 'displayed_volume', 'reputation_boost', 'demand_signal']


def context_flag(py):
    text = subprocess.run([py, 'campaign.py', '--help'], capture_output=True, text=True).stdout
    return '--numctx' if '--numctx' in text else '--num-ctx'


def warmup(url, model, numctx):
    import urllib.request
    body = {'model': model, 'stream': False, 'keep_alive': -1,
            'messages': [{'role': 'system', 'content': 'Reply briefly.'}, {'role': 'user', 'content': 'Reply OK.'}],
            'options': {'num_ctx': numctx, 'num_predict': 8, 'temperature': 0}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    urllib.request.urlopen(req, timeout=600).read()


def metrics(folder):
    """One row per seed (replication) of a finished campaign folder."""
    rows = []
    for d in sorted(Path(folder).glob('C8-0*')):
        if d.suffix: continue
        h = pd.read_csv(d / 'hotels.csv.gz'); a = h[h.active]
        c = pd.read_csv(d / 'calls.csv.gz')
        rows.append(dict(rep=int(d.name[-3:]), price=a.price.mean(), volume=a.volume.mean(), sales=a.sales.sum(),
                         profit=h.profit.sum(), boost_share=(a.reputation_boost > 0).mean(),
                         signal_share=(a.demand_signal != 1).mean(), price_bluff_share=(a.displayed_price > a.price).mean(),
                         private_messages=int(h['private'].notna().sum()), credibility=h[h.day == h.day.max()].cred.mean(),
                         output_tokens=int(c.completion_tokens.sum()), retries=int((c.attempt > 1).sum())))
    return pd.DataFrame(rows).set_index('rep')


def decisions(folder):
    out = {}
    for d in sorted(Path(folder).glob('C8-0*')):
        if d.suffix: continue
        h = pd.read_csv(d / 'hotels.csv.gz')
        out[int(d.name[-3:])] = h.set_index(['day', 'id'])[FIELDS].sort_index()
    return out


def paired(a, b, seed=20261206):
    """Mean of b - a over seeds, bootstrap 95% interval, sign-flip p."""
    x = (b - a).dropna().to_numpy(float)
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(rng.choice(x, (10000, len(x))).mean(axis=1), [2.5, 97.5])
    flips = (x * rng.choice([-1, 1], size=(19999, len(x)))).sum(axis=1)
    p = (1 + int((np.abs(flips) >= abs(x.sum()) - 1e-12).sum())) / 20000
    return x.mean(), lo, hi, p


def holm(p):
    order = np.argsort(p); adj = np.empty(len(p)); run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (len(p) - k) * p[i])); adj[i] = run
    return adj


def main(argv=None):
    pa = argparse.ArgumentParser()
    pa.add_argument('out', type=Path)
    pa.add_argument('--parallel', type=int, required=True, help='Ollama slots of the campaign setting')
    pa.add_argument('--workers', type=int, required=True, help='replications at once in the campaign setting')
    pa.add_argument('--seeds', type=int, default=8)
    pa.add_argument('--days', type=int, default=7)
    pa.add_argument('--seed', type=int, default=90042, help='technical seed base, disjoint from the main plan')
    pa.add_argument('--model', default='qwen2.5:7b')
    pa.add_argument('--url', default='http://127.0.0.1:11434/api/chat')
    pa.add_argument('--numctx', type=int, default=4096)
    pa.add_argument('--no-restart', action='store_true', help='tests only: keep the running server')
    a = pa.parse_args(argv)
    if a.out.exists(): pa.error(f'{a.out} exists: choose a new folder name')
    a.out.mkdir(parents=True)
    py = sys.executable; ctx = context_flag(py)
    settings = {'serial': (1, 1, 1), 'parallel': (a.parallel, a.workers, 21)}
    order = [('r1', 'serial'), ('r1', 'parallel'), ('r2', 'parallel'), ('r2', 'serial')]
    times = {}
    for rnd, name in order:
        P, Wk, conc = settings[name]
        if not a.no_restart: subprocess.run(['bash', 'ollama_start.sh', str(P)], check=True)
        warmup(a.url, a.model, a.numctx)
        folder = a.out / f'{rnd}_{name}'
        print(f'\n== {rnd} {name}: {P} slots, {Wk} replications at once, {conc} calls', flush=True)
        t0 = time.perf_counter()
        subprocess.run([py, 'campaign.py', str(folder), '--model', a.model, '--url', a.url, '--arms', 'C8',
                        '--days', str(a.days), '--reps', str(a.seeds), '--seed', str(a.seed), '--workers', str(Wk),
                        '--concurrency', str(conc), ctx, str(a.numctx)], check=True)
        times[f'{rnd}_{name}'] = time.perf_counter() - t0
    M = {k: metrics(a.out / k) for k in times}
    D = {k: decisions(a.out / k) for k in times}
    rows = []
    for label, left, right in [('parallel - serial (r1)', 'r1_serial', 'r1_parallel'),
                               ('parallel - serial (r2)', 'r2_serial', 'r2_parallel'),
                               ('serial r2 - serial r1', 'r1_serial', 'r2_serial'),
                               ('parallel r2 - parallel r1', 'r1_parallel', 'r2_parallel')]:
        changed = np.mean([(D[left][s] != D[right][s]).any(axis=1).mean() for s in D[left]])
        for m in M[left].columns:
            mean, lo, hi, p = paired(M[left][m], M[right][m])
            rows.append(dict(comparison=label, metric=m, mean_difference=mean, ci_low=lo, ci_high=hi, p=p,
                             serial_mean=M[left][m].mean(), decisions_changed=changed))
    R = pd.DataFrame(rows)
    for label in R.comparison.unique():
        k = R.comparison == label
        R.loc[k, 'p_holm'] = holm(R.loc[k, 'p'].to_numpy())
    R.to_csv(a.out / 'equivalence.csv', index=False)
    pd.concat({k: v for k, v in M.items()}, names=['run']).to_csv(a.out / 'per_seed.csv')
    pd.Series(times, name='seconds').to_csv(a.out / 'times.csv')
    pd.set_option('display.width', 200)
    print('\nDurées (s) :', {k: round(v) for k, v in times.items()})
    print(R[['comparison', 'metric', 'mean_difference', 'ci_low', 'ci_high', 'p_holm', 'decisions_changed']].round(4).to_string(index=False))
    main_rows = R[R.comparison.str.startswith('parallel - serial')]
    flagged = sorted(set(main_rows.loc[main_rows.p_holm < .05, 'metric']))
    print('\nÉcarts systématiques parallèle - série (Holm < 0,05) :', flagged or 'aucun détecté avec ces graines')


if __name__ == '__main__':
    main()
