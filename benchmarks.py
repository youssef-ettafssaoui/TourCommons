"""Conditional, symmetric one-day reference at fixed realized local demand.
No claim of a dynamic equilibrium. Uses the exact censored binomial expectation.
TourCommons 7.0: hotel capacities follow the plan's room ratio (--rooms).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom
from campaign import load, validate, n


def expected(D, q, v):
    if D <= 0: return np.zeros_like(q, dtype=float)
    return D * q * binom.cdf(v - 2, D - 1, q) + v * binom.sf(v - 1, D, q)


def reference(city, D):
    cap = city.agent_capacity
    N = city.n_agents
    p, v = np.meshgrid(np.arange(50, 301, 10), np.unique(np.rint(np.linspace(1, cap, 21)).astype(int)))
    pp, vv = 300, cap
    seen = set()
    for _ in range(100):
        # Equal reputations cancel. Signals cannot change fixed local D.
        q = 1 / (1 + (N - 1) * np.exp(120 / pp - 120 / p + .35 * (v - vv) / (v + (N - 1) * vv)))
        pay = (p - 40) * expected(D, q, v)
        own = (pp - 40) * expected(D, 1 / N, vv)
        gain = max(0, float(pay.max() - own))
        if gain < 1e-6 or (pp, vv) in seen: break
        seen.add((pp, vv))
        pos = np.unravel_index(pay.argmax(), p.shape)
        pp, vv = int(p[pos]), int(v[pos])
    # Symmetric profit optimum constrained by 70% of ecological K, a normative benchmark.
    coop = int(.7 * city.K / N)
    return pp, vv, float(own), gain, coop


def main(out):
    plan = load(out); o = plan['options']; results = []; cache = {}
    C = n.cities(o['rooms'])
    for arm in o['arms']:
        for r in range(1, o['reps'] + 1):
            path = out / f'{arm}-{r:03}'; validate(path, plan, arm, r)
            h = pd.read_csv(path / 'hotels.csv.gz')
            m = pd.read_csv(path / 'markets.csv.gz')
            for (d, t), x in h[h.active].groupby(['dest', 'day']):
                city = C[d]
                if len(x) != city.n_agents: continue
                D = int(m.loc[(m.dest == d) & (m.day == t), 'demand'].iloc[0])
                if D == 0: continue
                if (d, D) not in cache: cache[d, D] = reference(city, D)
                p, v, f, g, b = cache[d, D]

                def dist(price, vol):
                    return np.sqrt(((x.price - price) / 250) ** 2 + ((x.volume - vol) / city.agent_capacity) ** 2).mean()
                results.append(dict(arm=arm, rep=r, dest=d, day=t, D=D, p=p, v=v, gain=g, verified=g < 1e-6,
                                    d_nash=dist(p, v) if g < 1e-6 else np.nan, d_coop=dist(300, b),
                                    all_above_reference=int((x.profit > f).all()) if g < 1e-6 else np.nan))
    pd.DataFrame(results).to_csv(out / 'conditional_references.csv', index=False)


if __name__ == '__main__': main(Path(sys.argv[1]))
