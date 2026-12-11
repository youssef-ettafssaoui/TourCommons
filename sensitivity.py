"""Preview by default. Execute one-factor-at-a-time designs only with --execute. TourCommons 7.0.
--workers is passed to each campaign (replications in parallel processes)."""
import argparse, sys, subprocess, shlex
from pathlib import Path
grid = dict(discount=[.1, .2, .3, .4], lag=[1, 3, 5, 7], ratio=[3, 7.5, 15], rate=[.5, 1, 2],
            native=[.6, .8, .95], rooms=[1.0, 1.3, 1.6], audit=[0, .5, 1, 2], retention=[0, .7, 1],
            tau=[.75, 1.5, 3], overflow=[0, .25, .6], regen=[1.6, 2, 2.4], load=[1, 1.25, 1.5], noise=[0, .6, 1.2],
            amplitude=[.25, .5, .75])
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root'); p.add_argument('--model', default='')
    p.add_argument('--days', type=int, default=365); p.add_argument('--reps', type=int, default=5)
    p.add_argument('--workers', type=int, default=1); p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--execute', action='store_true')
    p.add_argument('--axes', choices=list(grid), nargs='+', default=list(grid))
    a = p.parse_args()
    for axis in a.axes:
        for v in grid[axis]:
            folder = str(Path(a.root) / (axis + '_' + str(v)))
            cmd = [sys.executable, 'campaign.py', folder, '--days', str(a.days), '--reps', str(a.reps),
                   '--arms', 'C5', 'C6', 'C7', 'C8', '--' + axis, str(v),
                   '--workers', str(a.workers), '--concurrency', str(a.concurrency)]
            if a.model: cmd += ['--model', a.model]
            print(shlex.join(cmd))
            if a.execute:
                subprocess.run(cmd, check=True)
                subprocess.run([sys.executable, 'analysis.py', folder], check=True)
