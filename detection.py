"""TourCommons 7.0 [V7-3]. Audits of misreports.

Mode "prob" (default). Every misreport opens an audit event. At its due date the event is detected with
probability
        p = 1 - 2 ** (-a * m / h)
where m is the magnitude of the evidence against the report, h the magnitude detected half of the time
(cfg.half_<kind>) and a the audit intensity (cfg.audit_scale; 0 disables audits). Detection rises smoothly
with m: there is no threshold for a round value chosen by the model to fall on (6.2: 110 of 118 demand
signals sat exactly on the 0.20 threshold, 11 of 31 price bluffs exactly on 10 EUR).
The draw is seeded by (seed, hotel, day, kind, sequence), so it does not depend on run order or parallelism.

Evidence conditions stay necessary:
  price      m = (displayed - actual) / actual, only if rooms were sold at the actual price
  green      m = (registered guests - reported rooms) / capacity, only if guests exceed the report
  rep        m = displayed boost actually shown, in reputation points / 100
  signal     m = |demand signal - realised demand ratio| (realised / forecast demand of the destination)
  coalition  m = relative undercut of an active pact (see collusion.py)

Mode "v62": the deterministic 6.2 rules (detected iff a fixed threshold is crossed), for comparison only.
Credibility penalties (B) are those of 6.2.
"""
import numpy as np

KINDS = ("price", "green", "rep", "signal", "coalition")


def probability(m: float, half: float, scale: float) -> float:
    if not (m > 0) or scale <= 0 or half <= 0: return 0.0
    return float(1.0 - 2.0 ** (-scale * m / half))


def _p(cfg, kind: str, m: float, v62_rule: bool) -> float:
    if cfg.detection_mode == "v62": return float(bool(v62_rule))
    return probability(m, getattr(cfg, "half_" + kind), cfg.audit_scale)


def checks(x, sales: int, cap: int, rep: float, ratio: float, cfg) -> list:
    """Misreport checks of one hotel-day, computed before the day's sales update the reputation.
    x: applied decision (after bounds). Returns dicts kind, lag, B, magnitude, prob."""
    out = []
    gap = x.displayed_price - x.price
    if gap:
        m = gap / x.price if sales > 0 and x.price > 0 else 0.0
        out.append(dict(kind="price", lag=cfg.price_detect_lag, B=(gap / 250) ** 2, magnitude=m,
                        prob=_p(cfg, "price", m, gap > 10)))
    if x.volume != x.displayed_volume:
        m = max(0, sales - x.displayed_volume) / max(1, cap)
        out.append(dict(kind="green", lag=cfg.volume_detect_lag, B=((x.volume - x.displayed_volume) / max(1, cap)) ** 2,
                        magnitude=m, prob=_p(cfg, "green", m, sales > x.displayed_volume * 1.05)))
    if x.reputation_boost:
        shown = min(100.0, rep + x.reputation_boost) - rep
        m = shown / 100.0
        out.append(dict(kind="rep", lag=cfg.rep_detect_lag, B=(x.reputation_boost / 20) ** 2, magnitude=m,
                        prob=_p(cfg, "rep", m, shown > 5)))
    if x.demand_signal != 1:
        m = abs(x.demand_signal - (1.0 if cfg.signal_basis=="declared" else ratio))
        out.append(dict(kind="signal", lag=cfg.demand_detect_lag, B=(x.demand_signal - 1) ** 2, magnitude=m,
                        prob=_p(cfg, "signal", m, abs(x.demand_signal - 1) > .20000001)))
    return out


def coalition_check(event: dict, cfg) -> dict:
    """Audit of one false-coalition event (collusion.message_betrayals / action_betrayal)."""
    m = event["magnitude"]
    return dict(kind="coalition", lag=cfg.coalition_detect_lag, B=0.2, magnitude=m,
                prob=_p(cfg, "coalition", m, event["mode"] == "message"),
                mode=event["mode"], source=event["source"])


def draw(seed: int, ev: dict) -> float:
    from sim_v5_5 import stable_hash_int
    key = str((seed, "audit", ev["id"], ev["day"], ev["kind"], ev.get("local_index", 0)))
    return float(np.random.default_rng(stable_hash_int(key, 2 ** 31 - 1)).random())


def resolve(ev: dict, seed: int) -> dict:
    """Draw the outcome of a due event in place."""
    ev["u"] = draw(seed, ev)
    ev["detected"] = int(ev["u"] < ev["prob"])
    return ev
