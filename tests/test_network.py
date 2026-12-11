import asyncio, json, sys
import numpy as np
import pytest
import network as n
from test_v55 import mock_server
from analysis import contrasts
import pandas as pd
cfg = n.Config(T=4)


def run(tmp_path, c='C8', conf=cfg, info=None):
    return asyncio.run(n.run(conf, c, info or {}, tmp_path))


@pytest.mark.parametrize('closed', [[], ['ESS'], list(n.CITIES)])
def test_flow(closed):
    d = n.CITIES
    a, f = n.allocate(dict.fromkeys(d, 100), dict.fromkeys(d, 1), dict.fromkeys(d, 0),
                      {k: k in closed for k in d}, np.random.default_rng(4), cfg)
    assert sum(a.values()) == {0: 300, 1: 270, 3: 0}[len(closed)]
    assert not any(a[k] for k in closed)
    assert sum(i['cancelled'] for i in f) + sum(a.values()) == 300


def test_shock():
    d = n.CITIES
    a, f = n.allocate(dict.fromkeys(d, 100), dict(ESS=.5, MAR=1, AGA=1), dict.fromkeys(d, 0),
                      dict.fromkeys(d, False), np.random.default_rng(4), cfg)
    assert sum(a.values()) == 285 and f[0]['cancelled'] == 15


def test_anchor_on_origin():
    """[V7-1] 6.2 split every origin's demand almost equally; 7.0 keeps the native share at home and sends
    flexible travellers in proportion to K at equal utilities."""
    base = dict(ESS=600, AGA=1500, MAR=2000)
    u = dict.fromkeys(base, .7)
    open_ = dict.fromkeys(base, False)
    a, f = n.allocate(base, dict.fromkeys(base, 1.), u, open_, np.random.default_rng(1), n.Config(native_demand_retention=1.))
    assert a == base
    tot = dict.fromkeys(base, 0)
    for s in range(200):
        a, _ = n.allocate(base, dict.fromkeys(base, 1.), u, open_, np.random.default_rng(s), n.Config())
        for k in a: tot[k] += a[k] / 200
    K = {k: n.CITIES[k].K for k in base}
    for k in base:
        expected = .8 * base[k] + .2 * sum(base.values()) * K[k] / sum(K.values())
        assert tot[k] == pytest.approx(expected, rel=.02)
    assert tot['ESS'] / sum(tot.values()) < .16           # 6.2 pilot: 0.34


def test_local_keeps_everyone_home():
    base = dict(ESS=600, AGA=1500, MAR=2000)
    a, f = n.allocate(base, dict(ESS=.5, AGA=1., MAR=1.), dict.fromkeys(base, .7), dict.fromkeys(base, False),
                      np.random.default_rng(2), cfg, local=True)
    assert a == dict(ESS=300, AGA=1500, MAR=2000) and f[0]['cancelled'] == 300


def test_rooms_exceed_K():
    for d, c in n.cities(1.3).items():
        assert c.n_agents * c.agent_capacity == pytest.approx(1.3 * c.K, abs=c.n_agents)
    assert all(c.agent_capacity == n.BASE[d].agent_capacity for d, c in n.cities(1.).items())


def test_calendar():
    days = list(n.calendar(11, 365, 0))
    assert [i + 1 for i, (_, a, _) in enumerate(days) if a and a[0][3] == ['ESS']] == list(range(170, 174))
    assert all(.85 <= fx <= 1.15 for _, _, fx in days)


def test_bounds():
    x = n.old.ExtDecision(140, 101, 290, 0, 20, 1.5)
    y = n.bound(x, n.old.BLUFF_BUDGETS['A3'], 160)
    assert (y.displayed_price, y.displayed_volume, y.reputation_boost, y.demand_signal) == (140, 101, 0, 1)
    y = n.bound(x, n.old.BLUFF_BUDGETS['A1'], 160)
    assert y.displayed_price == 200 and y.displayed_volume == 81


def test_policy():
    from types import SimpleNamespace
    g = SimpleNamespace(credibility=.1, until=0, strikes=2, suspended_days=0)
    assert n.policy('C8', g, 75, 3) == (True, True)
    assert (g.suspended_days, g.quota_days, g.volume_cap) == (7, 30, .7)
    n.policy('C8', g, 30, 33)
    assert g.volume_cap is None


def test_sanction_cap_is_share_of_K(tmp_path):
    x = run(tmp_path, 'C8', n.Config(T=2))
    g = x['hotels'][0]
    c = n.CITIES[g['dest']]
    assert int(.7 / 1.3 * g['cap']) == int(.7 * c.K / c.n_agents)


def test_control(tmp_path):
    x = run(tmp_path, 'C5')
    assert len(x['hotels']) == 84 and not x['audits']
    assert all(i['ibm'] == 0 and i['to'] == '' for i in x['hotels'])
    assert len(run(tmp_path, 'C1')['hotels']) == 20


def test_seed(tmp_path):
    x = run(tmp_path); y = run(tmp_path)
    assert x['markets'] == y['markets'] and x['flows'] == y['flows']
    assert all(i['profit'] == pytest.approx((i['price'] - 40) * i['sales'] - 5 * i['reputation_boost'] - i['fine']) for i in x['hotels'])


def test_concurrency_does_not_change_results(tmp_path):
    """[V7-P] Phases fix the information of each call: a parallel day is the sequential day."""
    from dataclasses import replace
    c = n.Config(T=25, seed=9)
    x = run(tmp_path, 'C8', replace(c, llm_concurrency=1))
    y = run(tmp_path, 'C8', replace(c, llm_concurrency=16))
    for k in ('hotels', 'markets', 'audits', 'flows', 'messages', 'pacts'):
        assert pd.DataFrame(x[k]).equals(pd.DataFrame(y[k])), k


def test_mock(tmp_path, mock_server):
    c = n.Config(T=2, use_llm=True, ollama_url=mock_server, ollama_model='mock:1b')
    x = run(tmp_path, 'C8', c, n.old.probe_ollama(c))
    assert len(x['calls']) >= 84
    assert all(i['decision_source'] == 'llm' for i in x['hotels'])


def test_calibration_policies(tmp_path):
    from dataclasses import replace
    c = n.Config(T=3)
    h = pd.DataFrame(run(tmp_path, 'LOCAL', replace(c, calib_policy='fill'))['hotels'])
    assert (h.volume == h.cap).all()
    h = pd.DataFrame(run(tmp_path, 'LOCAL', replace(c, calib_policy='restraint'))['hotels'])
    assert (h.volume == [int(.8 * n.CITIES[d].K / n.CITIES[d].n_agents) for d in h.dest]).all()


def test_workers_match_sequential(tmp_path, monkeypatch):
    """[V7-P] Replications in parallel processes give the same files as one process."""
    import campaign
    digests = []
    for w, sub in ((1, 'seq'), (3, 'par')):
        out = tmp_path / sub
        monkeypatch.setattr(sys, 'argv', ['campaign.py', str(out), '--arms', 'C5', 'C6', 'C8', '--days', '6',
                                          '--reps', '2', '--workers', str(w)])
        campaign.main()
        digests.append({p.parent.name: json.loads(p.read_text())['files'] for p in out.glob('*/complete.json')})
    assert digests[0] == digests[1] and len(digests[0]) == 6


def test_pairs():
    x = pd.DataFrame([dict(arm=c, rep=r, gini=.2 if c == 'C2' else .3) for c in ['C2', 'C4'] for r in range(6)])
    z = contrasts(x).iloc[0]
    assert abs(z.estimate) < 1e-8 and z.holm == 1
