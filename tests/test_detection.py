"""[V7-3] Probabilistic audits without thresholds on round values."""
import asyncio
from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
import detection as det
import network as n

cfg = n.Config()
v62 = replace(cfg, detection_mode='v62')


def dec(**k):
    base = dict(price=150., volume=100, displayed_price=150., displayed_volume=100, reputation_boost=0, demand_signal=1.)
    base.update(k)
    return n.old.ExtDecision(**base)


def test_probability_curve():
    assert det.probability(0, .1, 1) == 0 and det.probability(.1, .1, 0) == 0
    assert det.probability(.1, .1, 1) == pytest.approx(.5)
    assert det.probability(.2, .1, 1) == pytest.approx(.75)
    xs = np.linspace(0.001, 1, 200)
    ps = [det.probability(x, .25, 1) for x in xs]
    assert all(b > a for a, b in zip(ps, ps[1:]))


def test_no_jump_at_6_2_thresholds():
    # 6.2: signal 1.20 never detected, 1.21 always; price +10 EUR never, +10.5 always.
    lo = det.checks(dec(demand_signal=1.20), 50, 160, 50, 1., cfg)[0]['prob']
    hi = det.checks(dec(demand_signal=1.21), 50, 160, 50, 1., cfg)[0]['prob']
    assert 0 < lo < hi < lo + .03
    lo = det.checks(dec(displayed_price=160.), 50, 160, 50, 1., cfg)[0]['prob']
    hi = det.checks(dec(displayed_price=160.5), 50, 160, 50, 1., cfg)[0]['prob']
    assert 0 < lo < hi < lo + .03


def test_evidence_conditions():
    price = det.checks(dec(displayed_price=180.), 0, 160, 50, 1., cfg)[0]
    assert price['kind'] == 'price' and price['prob'] == 0          # nothing sold: no transaction to compare
    green = det.checks(dec(volume=100, displayed_volume=70), 60, 160, 50, 1., cfg)[0]
    assert green['kind'] == 'green' and green['prob'] == 0          # guests within the report
    green = det.checks(dec(volume=100, displayed_volume=70), 90, 160, 50, 1., cfg)[0]
    assert green['magnitude'] == pytest.approx(20 / 160) and green['prob'] > .5
    sig = det.checks(dec(demand_signal=1.3), 50, 160, 50, 1.3, replace(cfg,signal_basis="realised"))[0]
    assert sig['prob'] == 0                                         # the signal matched realised demand


def test_v62_mode_keeps_6_2_rules():
    p = lambda **k: [c['prob'] for c in det.checks(dec(**k), 50, 160, 50, 1., v62)]
    assert p(demand_signal=1.2) == [0] and p(demand_signal=1.3) == [1]
    assert p(displayed_price=160.) == [0] and p(displayed_price=165.) == [1]
    assert p(reputation_boost=5) == [0] and p(reputation_boost=10) == [1]


def test_draw_is_order_free_and_calibrated():
    evs = [dict(id='AGA_A6', day=d, kind='rep', seq=d, prob=.3) for d in range(1, 4001)]
    u1 = [det.draw(7, e) for e in evs]
    u2 = [det.draw(7, e) for e in reversed(evs)][::-1]
    assert u1 == u2
    rate = np.mean([det.resolve(dict(e), 7)['detected'] for e in evs])
    assert abs(rate - .3) < .03


def test_audit_scale_zero_disables():
    off = replace(cfg, audit_scale=0)
    assert all(c['prob'] == 0 for c in det.checks(dec(displayed_price=200., reputation_boost=15), 50, 160, 50, 1., off))


def test_engine_resolves_due_events(tmp_path):
    x = asyncio.run(n.run(n.Config(T=15, seed=11), 'C6', {}, tmp_path))
    a = pd.DataFrame(x['audits'])
    assert a.loc[a.in_horizon, 'detected'].notna().all()
    assert a.loc[~a.in_horizon, 'detected'].isna().all()
    assert a.prob.between(0, 1).all() and (a.detected.dropna().isin([0, 1])).all()
