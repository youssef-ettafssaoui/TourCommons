"""[V7-4] One honesty bonus per active hotel-day, in every arm (6.2 added it twice without bluffing)."""
import asyncio
import numpy as np
import pandas as pd
import pytest
import network as n


def final_cred(tmp_path, arm, T=3, **k):
    x = asyncio.run(n.run(n.Config(T=T, seed=5, **k), arm, {}, tmp_path))
    h = pd.DataFrame(x['hotels'])
    return h, h[h.day == T].set_index('id').cred


def test_record_sales_leaves_credibility(tmp_path):
    cfg = n.Config()
    g = n.Agent('ESS_A3', 'A3', cfg, None, n.CITIES['ESS'], False, 1)
    g.credibility = .5
    g.record_sales(10, n.old.ExtDecision(150, 100, 150, 100))
    assert g.credibility == .5


@pytest.mark.parametrize('arm', ['C2', 'C5'])
def test_no_double_bonus(tmp_path, arm):
    # 6.2: 0.5 + 3 x 0.04 = 0.62 here (check_llm62 C2 showed 0.58 after 2 days).
    h, c = final_cred(tmp_path, arm)
    assert np.allclose(c, .5 + 3 * .02)


def test_honest_ceiling_equal_across_arms(tmp_path):
    _, c5 = final_cred(tmp_path, 'C5', T=10)
    h, c6 = final_cred(tmp_path, 'C6', T=10)
    honest = [i for i in c6.index if i[-2:] in ('A3', 'A8')]       # no bluff budget: never misreport
    assert not h[h.id.isin(honest)].misreports.any()
    assert np.allclose(c6[honest], c5[honest])
    assert np.allclose(c5, .5 + 10 * .02)


def test_misreport_day_has_no_bonus():
    from types import SimpleNamespace
    cfg = n.Config()
    g = SimpleNamespace(credibility=.5)
    n.honest_update(g, True, True, cfg); assert g.credibility == .5
    n.honest_update(g, False, False, cfg); assert g.credibility == .5
    n.honest_update(g, True, False, cfg); assert g.credibility == pytest.approx(.52)
