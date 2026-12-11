"""TourCommons 7.0 [V7-1]. Calibration check, without an LLM: does collapse depend on the hotels' choices?

Each arm runs under counterfactual hotel policies:
  fill       every hotel offers all its rooms (honest, EUR150)
  restraint  every hotel offers at most --share of its ecological share K/n (honest, EUR150)
  profile    the heuristic profiles A1-A8 of the engine
A calibration is usable for the commons question when destinations collapse under fill and survive under
restraint. Replications run in parallel processes (--workers). Accepts every campaign.py option.

    python calibrate.py calibration.csv --arms LOCAL C5 --days 365 --reps 10 --workers 8
"""
import asyncio, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import pandas as pd
import network as n
import campaign


def one(job):
    o, arm, policy, r = job
    cfg = replace(campaign.config(o, o['seed'] + 100 * r), use_llm=False, ollama_model='', calib_policy=policy,
                  calib_share=o['share'])
    with tempfile.TemporaryDirectory() as tmp:
        x = asyncio.run(n.run(cfg, arm, {}, tmp, o['rate'], o['discount']))
    m = pd.DataFrame(x['markets'])
    out = []
    for d, g in m.groupby('dest'):
        K = n.CITIES[d].K
        out.append(dict(arm=arm, policy=policy, rep=r, dest=d, collapsed=int(g.collapsed.any()),
                        first=int(g[g.collapsed].day.min()) if g.collapsed.any() else o['days'],
                        P_mean=g.P.mean(), P_max=g.P.max(), load_mean=(g.visitors / K).mean(),
                        load_max=(g.visitors / K).max(), demand_vs_forecast=(g.demand.sum() / max(1, g.forecast.sum()))))
    return out


def main(argv=None):
    p = campaign.parser()
    p.add_argument('--policies', nargs='+', choices=['fill', 'restraint', 'profile'],
                   default=['fill', 'restraint', 'profile'])
    p.add_argument('--share', type=float, default=.8)
    p.set_defaults(arms=['LOCAL', 'C5'], days=365, reps=10)
    a = p.parse_args(argv)
    o = {k: v for k, v in vars(a).items() if k not in ('out', 'workers', 'policies')}
    o['model'] = ''
    jobs = [(o, arm, pol, r) for arm in a.arms for pol in a.policies for r in range(1, a.reps + 1)]
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as pool: parts = list(pool.map(one, jobs))
    else:
        parts = [one(j) for j in jobs]
    df = pd.DataFrame([row for part in parts for row in part])
    df.to_csv(a.out, index=False)
    s = df.groupby(['arm', 'policy', 'dest']).agg(collapse=('collapsed', 'mean'), first=('first', 'mean'),
                                                  P_max=('P_max', 'mean'), load=('load_mean', 'mean'))
    print(s.round(3).to_string())
    return df


if __name__ == '__main__': main(sys.argv[1:])
