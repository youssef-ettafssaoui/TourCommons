"""One unit per independent network replication, strict pairing, no daily pseudo-replicates. TourCommons 7.0."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from campaign import validate, load, n


def rho(x, y):
    if x.nunique() < 2 or y.nunique() < 2: return np.nan
    return float(spearmanr(x, y).statistic)


def summary(folder, T, c, r):
    def read(name): return pd.read_csv(folder / (name + '.csv.gz'))
    h, m, a, f, msg, pk = map(read, ['hotels', 'markets', 'audits', 'flows', 'messages', 'pacts'])
    ids = ['ESS'] if c in n.ARMS[:4] else list(n.CITIES)
    if len(h) != T * sum(n.CITIES[d].n_agents for d in ids) or len(m) != T * len(ids) or h.duplicated(['day', 'id']).any() or m.duplicated(['day', 'dest']).any(): raise ValueError(folder)
    if not (h.sales.between(0, h.volume).all() and (h.volume <= h.cap).all() and (m.sold <= m.demand).all()
            and (f.raw + f.displaced == f[ids].sum(axis=1) + f.cancelled).all() and (f.cancelled >= 0).all()): raise ValueError('Accounting')
    s = h.groupby('id').profit.sum()
    gap = np.abs(s.values[:, None] - s.values).mean()
    active = h[h.active].copy()
    active['talk'] = active.public.fillna('').str.contains(r'(?i)reduc|sustain|protect|conserv|limit|cut |lower volume|pollution').astype(int)
    active['restraint'] = 1 - active.volume / active.cap
    correlations = [rho(g.talk, g.restraint) for _, g in active.groupby('id')]
    demand = m.pivot(index='day', columns='dest', values='demand')
    resolved = a[a.detected.notna()]
    res = dict(arm=c, rep=r, T=T, RR=1 - m.groupby('dest').collapsed.max().mean(),
               first=min(m[m.collapsed].day.min(), T) if m.collapsed.any() else T, failed=int(m.collapsed.any()),
               pollution=m.P.mean(), pollution_sum=m.P.sum(), profit=s.sum(),
               gini=gap / (2 * s.mean()) if s.min() >= 0 and s.mean() > 0 else np.nan,
               IBM=h.ibm.mean(), trust=h[h.day == T].cred.mean(), fines=h.fine.sum(),
               IM=(demand.diff().abs().sum(axis=1) / demand.sum(axis=1).replace(0, np.nan)).iloc[1:].mean(),
               migrated=sum(f.loc[f.origin != d, d].sum() for d in ids), stayed=f.stay.sum(), cancelled=f.cancelled.sum(),
               speech=np.nanmean(correlations) if np.isfinite(correlations).any() else np.nan,
               speech_n=int(np.isfinite(correlations).sum()), active=len(active), clipped=active.clipped.mean(),
               audits=len(a), resolved=len(resolved),
               # [V7-3] realised detection among resolved events, and the mean detection probability of all events
               detection=resolved.detected.mean() if len(resolved) else np.nan,
               candidate_gaps=h.candidate_gaps.sum(), detection_p=resolved.prob.mean() if len(resolved) else np.nan)
    for d in ids:
        g = m[m.dest == d]
        res[d + '_P'] = g.P.mean()
        res[d + '_Pmax'] = g.P.max()
        res[d + '_first'] = g[g.collapsed].day.min() if g.collapsed.any() else T
        res[d + '_alive'] = int(not g.collapsed.any())
        res[d + '_sold'] = g.sold.sum()
        res[d + '_share'] = g.sold.sum() / max(1, m.sold.sum())
        res[d + '_load'] = (g.visitors / n.CITIES[d].K).mean()
        res[d + '_sdi'] = h.loc[h.dest == d, "profit"].sum() * (100 - g.P.mean()) / (100 * n.CITIES[d].K * n.CITIES[d].n_agents)
    for kind in n.det.KINDS:
        z = a[a.kind == kind]; zr = z[z.detected.notna()]
        res[kind + '_n'] = len(z)
        res[kind + '_det'] = zr.detected.mean() if len(zr) else np.nan
        res[kind + '_p'] = zr.prob.mean() if len(zr) else np.nan
    # [V7-7] coalitions and collusion
    co = a[a.kind == 'coalition']
    res.update(betray_message=int((co['mode'] == 'message').sum()), betray_action=int((co['mode'] == 'action').sum()),
               pacts_structured=int((pk.source == 'structured').sum()), pacts_nl=int((pk.source == 'nl').sum()),
               pact_adherence=pk.adherence.mean() if len(pk) else np.nan,
               messages=len(msg), private_messages=int((msg.channel == 'private').sum()))
    for code in n.col.CODES:
        res['nl_' + code] = msg[code].mean() if len(msg) else np.nan
    res['nl_price_fixing_private'] = msg.loc[msg.channel == 'private', 'price_fixing'].mean() if (msg.channel == 'private').any() else np.nan
    for key, start, end in [('early', 1, 100), ('late', 200, 365)]:
        if T < end: continue
        z = h[h.day.between(start, end)].groupby(['dest', 'id']).profit.sum().reset_index()
        gains = []
        for d, g in z.groupby('dest'):
            def avg(pids): return g.loc[g.id.str[-2:].isin(pids), 'profit'].mean()
            baseline = avg(['A3', 'A8'])
            if baseline > 0: gains.append(avg(['A4', 'A6']) / baseline - 1)
        res[key] = np.mean(gains) if gains else np.nan
        res[key + '_cities'] = len(gains)
    return res


def contrasts(df):
    tests = [('H5', 'C4', 'C2', 'gini', 1.5, 0), ('H6_bundle', 'C5', 'C2', 'first', 1, 20),
             ('mobility', 'C5', 'LOCAL', 'ESS_first', 1, 0), ('shocks', 'C5', 'NO_SHOCK', 'pollution', 1, 0),
             ('bluff', 'C6', 'C5', 'pollution', 1, 0), ('advice', 'C7', 'C6', 'RR', 1, 0),
             ('H8_increment', 'C8', 'C7', 'RR', 1, 0), ('H10_proxy', 'C4', 'C2', 'speech', 1, 0)]
    for k in ['GREEN', 'PRICE', 'REP', 'COAL', 'SIGNAL']:
        tests.append(('H9_' + k, 'C6', 'NO_' + k, 'pollution', 1, 0))
    for k in ['CAP', 'FINE']: tests.append((k, k, 'C7', 'RR', 1, 0))
    for name, key, threshold in [('H7_short', 'early', .3), ('H7_long', 'late', 0), ('H9_rate', 'green_det', .4)]:
        tests.append((name, 'C6', 'C6', key, 0, threshold))
    rng = np.random.default_rng(2026); out = []
    for name, l, r, k, m, t in tests:
        if k not in df or not {l, r} <= set(df.arm): continue
        w = df.pivot(index='rep', columns='arm', values=k)
        x = (w[l] - m * w[r] - t).dropna().to_numpy()
        row = dict(test=name, left=l, right=r, metric=k, scale=m, threshold=t, n=len(x),
                   estimate=x.mean() if len(x) else np.nan, lo=np.nan, hi=np.nan, p=np.nan)
        if len(x) >= 5 and len(x) == len(w):
            row['lo'], row['hi'] = np.quantile(rng.choice(x, (10000, len(x))).mean(axis=1), [.025, .975])
            null = (x * rng.choice([-1, 1], size=(19999, len(x)))).mean(axis=1)
            row['p'] = (1 + sum(abs(null) >= abs(x.mean()) - 1e-12)) / 20000
        out.append(row)
    z = pd.DataFrame(out)
    if len(z): z['holm'] = n.old.holm(z.p.fillna(1).tolist()); z.loc[z.p.isna(), 'holm'] = np.nan
    return z


def analyze(out):
    plan = load(out); o = plan['options']; rows = []
    for c in o['arms']:
        for r in range(1, o['reps'] + 1):
            path = out / f'{c}-{r:03}'
            validate(path, plan, c, r)
            rows.append(summary(path, o['days'], c, r))
    df = pd.DataFrame(rows)
    df.to_csv(out / 'replications.csv', index=False)
    df.groupby('arm').mean(numeric_only=True).to_csv(out / 'means.csv')
    contrasts(df).to_csv(out / 'contrasts.csv', index=False)
    print(df.groupby('arm')[['first', 'RR', 'pollution', 'gini', 'IBM', 'trust', 'detection']].mean().round(4))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, k, title in zip(axes, ['RR', 'pollution'], ['Surviving destinations (share)', 'Mean pollution (0–100)']):
        for j, (c, g) in enumerate(df.groupby('arm')):
            ax.scatter([j] * len(g), g[k], alpha=.45, color='#197875')
            ax.plot(j, g[k].mean(), '_', ms=15, color='black')
        ax.set_xticks(range(df.arm.nunique()), sorted(df.arm.unique()), rotation=65)
        ax.set_title(title)
    fig.suptitle(f"TourCommons {n.VERSION} | {o['model'] or 'HEURISTIC'} | {o['days']} days | {o['reps']} replications")
    fig.tight_layout(); fig.savefig(out / 'overview.png', dpi=180); plt.close(fig)


if __name__ == '__main__': analyze(Path(sys.argv[1]))
