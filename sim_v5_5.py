#!/usr/bin/env python3
"""
══════════════════════════════════════════════════════════════════════════════════════
  LLM MULTI-AGENT SIMULATION — SUSTAINABLE TOURISM (SCIENTIFIC v5.5)
  Single and multi-destination | Five bluff types | Graduated sanctions
  Conditions C1–C10 | Hypotheses H1–H10
  Anonymised for peer review.

  LLM backend: local Ollama (default qwen2.5:14b, the model of Study 2)

  v5.5 changes (corrections following the review of v5.4):
    [V55-1]  Same-day information: the prompt of day t shows day t and the demand the market uses on day t
             (v5.4 showed the state of day t-1).
    [V55-2]  Nash reference = symmetric equilibrium of the one-day game actually implemented in
             Market.allocate_level2 (exact expected sales, demand of the day), with a deviation check;
             cooperative reference = joint optimum (p_max, largest sustainable volume S*).
    [V55-3]  Price entropy computed from discrete shares on fixed bins, normalised to 0–1
             (v5.4 used histogram densities and could be negative).
    [V55-4]  Commitments parsed from BROADCAST messages and checked against the decisions that follow
             (v5.4 compared a decision with itself). The cut rate after an announcement is compared
             with the cut rate after messages without an announcement.
    [V55-5]  Hypothesis criteria rewritten: no day-150 threshold (H1), SDI and pollution (H2),
             competing-event T* (H3), behaviour-anchored concordance (H4), difference-in-differences (H7),
             comparative detection test (H9). Each verdict uses a 95% CI and a pre-set threshold.
    [V55-6]  Evidence-based bluff detection: a bluff is detected when data produced by the simulation
             contradict it (transactions, registered guests, realised demand, occupancy-based reputation).
             No fixed detection probability. Detections are published as audit notices.
             The v5.4 rule is kept for replication: --detection legacy.
    [V55-7]  Imposed bluff effects (allocation bonus, revenue clawback) are off by default;
             --bluff-market-effect restores the v5.4 values as a sensitivity variant.
    [V55-8]  Bluffing instructions appear in the prompts only in conditions where bluffing is allowed.
    [V55-9]  One factor per contrast: C4 = C2 + bluffing (same 5 agents and profiles); C10 = C3 + sanctions
             (single destination). Group size is a sensitivity variant. Omnibus tests within each family only.
    [V55-10] Sanctions triggered by observed behaviour (rooms above the cap while ecological risk is high);
             fines per excess room; the quota is a hard room cap (v5.4: 5% fine, 70% multiplier).
    [V55-11] Agents renamed A1–A8 (hypotheses keep H1–H10).
    [V55-12] Fail closed: the exact model is required (no substitution); no silent heuristic campaign;
             model digest and server version recorded; a run manifest is checked before resuming.
    [V55-13] Deterministic per-call seeds (independent of scheduling); fixed num_ctx with a saturation check;
             missing required fields are schema errors (retried); requested values and clipping stored.
    [V55-14] Sensitivity runs labelled in single and multi-destination runs, common random numbers,
             10 replications per variant by default.
    [V55-15] Pre-specified contrasts: paired differences with 95% bootstrap CIs, Holm adjustment within
             each family, effect sizes and smallest effects of interest. All outputs in --results-dir.

  v5.4 changes:
    [V54-1] Native-demand retention plus capacity-aware flexible destination allocation
    [V54-2] Multi-destination ecological calibration with non-degenerate stress
    [V54-3] Episode-based graduated sanctions with cooldown and de-escalation
    [V54-4] Kaplan-Meier, RMST, and log-rank analysis for censored collapse times
  Earlier change logs (v5.3.2 and before): see the v5.4 file.

Requirements:
    pip install numpy scipy pandas matplotlib seaborn
    ollama serve && ollama pull qwen2.5:14b

Usage:
    python sim_v5_5.py --mode check --use-llm --ollama-model qwen2.5:14b
    python sim_v5_5.py --mode test --no-llm --results-dir results_test
    python sim_v5_5.py --mode calibrate --no-llm --results-dir results_calibration
    python sim_v5_5.py --mode full --use-llm --ollama-model qwen2.5:14b --replications 30 --results-dir results_main
    python sim_v5_5.py --mode sensitivity --use-llm --ollama-model qwen2.5:14b --sens-reps 10 --results-dir results_sens
    python sim_v5_5.py --mode analyze --results-dir results_main
══════════════════════════════════════════════════════════════════════════════════════
"""

import os, re, sys, json, math, asyncio, logging, argparse, hashlib, tempfile, time, contextvars
from datetime import datetime, timezone
import urllib.request, urllib.error
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Tuple
import numpy as np
from scipy import stats, optimize

CODE_VERSION = "5.5"

# 0. UTILITIES

def stable_hash_int(s: str, modulo: int = 10_000) -> int:
    """[P4] Reproducible MD5 hash across Python sessions."""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16) % modulo


class LLMSchemaError(ValueError):
    """A syntactically valid LLM JSON response violates the decision schema."""


def _finite_float(value, default: float, field_name: str) -> float:
    """Coerce a nullable JSON scalar to a finite float or raise a schema error."""
    if value is None or value == "": return float(default)
    if isinstance(value,bool): raise LLMSchemaError(f"{field_name} must be numeric, not boolean")
    try: result=float(value)
    except (TypeError,ValueError) as e:
        raise LLMSchemaError(f"{field_name} must be numeric; received {type(value).__name__}") from e
    if not math.isfinite(result): raise LLMSchemaError(f"{field_name} must be finite")
    return result


def _finite_int(value, default: int, field_name: str,
                coercions: Optional[List[str]]=None) -> int:
    """Coerce a nullable numeric scalar to an integer and audit any rounding."""
    if value is None or value == "": return int(default)
    numeric=_finite_float(value,float(default),field_name)
    if numeric.is_integer(): return int(numeric)
    # Round halves away from zero: deterministic and intuitive for count fields.
    rounded=int(math.floor(numeric+0.5) if numeric>=0 else math.ceil(numeric-0.5))
    if coercions is not None:
        coercions.append(f"{field_name}:{numeric:.12g}->{rounded}")
    return rounded


def _nullable_text(value, limit: int) -> str:
    """Convert nullable text fields while avoiding the artificial string 'None'."""
    return "" if value is None else str(value)[:limit]

# 0b. STATISTICAL HELPERS [V55-15]

def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n <= 0: return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def newcombe(ka: int, na: int, kb: int, nb: int) -> Tuple[float, float, float]:
    """Risk difference pb - pa with the Newcombe hybrid Wilson 95% interval."""
    if na <= 0 or nb <= 0: return (float("nan"),) * 3
    pa, pb = ka / na, kb / nb; (la, ua), (lb, ub) = wilson(ka, na), wilson(kb, nb); d = pb - pa
    return (d, d - math.sqrt((pb - lb) ** 2 + (ua - pa) ** 2), d + math.sqrt((ub - pb) ** 2 + (pa - la) ** 2))


def holm(pvalues: List[float]) -> List[float]:
    """Holm step-down adjustment; NaN p-values stay NaN and do not count."""
    p = np.asarray(pvalues, dtype=float); out = np.full(len(p), np.nan)
    idx = [i for i in range(len(p)) if np.isfinite(p[i])]; m = len(idx); running = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda j: p[j])):
        running = max(running, min(1.0, (m - rank) * p[i])); out[i] = running
    return out.tolist()


def hedges_g(x, y) -> float:
    """Standardised mean difference y - x with the small-sample correction."""
    x = np.asarray(x, float); y = np.asarray(y, float); nx, ny = len(x), len(y)
    if nx < 2 or ny < 2: return float("nan")
    sp = math.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    return float((y.mean() - x.mean()) / sp * (1 - 3 / (4 * (nx + ny) - 9))) if sp > 0 else float("nan")


def cliff_delta(x, y) -> float:
    """Cliff's delta, P(Y > X) - P(Y < X)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) == 0 or len(y) == 0: return float("nan")
    return float(((y[:, None] > x[None, :]).sum() - (y[:, None] < x[None, :]).sum()) / (len(x) * len(y)))


def practical_verdict(est: float, lo: float, hi: float, threshold: float) -> str:
    """Rule of Study 2: meaningful if the whole CI lies beyond the threshold (either direction);
    compatible if only the estimate does; below the threshold otherwise."""
    if not all(np.isfinite([est, lo, hi])): return "not computable"
    if lo >= threshold or hi <= -threshold: return "practically meaningful"
    return "compatible with a meaningful effect" if abs(est) >= threshold else "below the practical threshold"


def directional_verdict(est: float, lo: float, hi: float, threshold: float, direction: str = "greater") -> str:
    """Verdict of a directional hypothesis: supported if the whole 95% CI lies beyond the threshold in the
    predicted direction; consistent but not established if only the estimate does; not supported otherwise."""
    if not all(np.isfinite([est, lo, hi])): return "not computable"
    if direction == "greater":
        return "supported" if lo >= threshold else ("consistent but not established" if est >= threshold else "not supported")
    return "supported" if hi <= threshold else ("consistent but not established" if est <= threshold else "not supported")


# 0c. COMMITMENT EXTRACTION [V55-4]
# Port of the rule-based extraction used in Study 2 (analysis/commitments.py), with agent ids A1–A8.
# A candidate needs a first-person subject, a reduction verb and, within 40 characters, a volume noun, with
# no price word in between. Classes, by precedence: immediate > deferred > conditional > collective > past >
# negated. Only immediate, deferred and conditional statements are own commitments. Rule-based extraction is
# approximate and must be validated against manual coding before any claim beyond concordance.

_SUBJ = (r"(?:\bi\b|\bi'll\b|\bi'm\b|\bwe\b|\bwe'll\b|\bwe're\b|\bour\b|\bmy\b|\bmyself\b|"
         r"(?:hotel|\(?[ah]\d\)?)\s+(?:will|is|also|shall|commits?|plans?))")
_VERB = r"\b(?:reduc|cut|lower|limit|cap|decreas|scal(?:e|ing) back|trim)\w*"
_NOUN = r"\b(?:volume|capacity|rooms?|occupancy|inventory)\b"
_NEG = re.compile(r"\b(?:not|never|no longer|won't|wont|cannot|can't|don't|doesn't|refuse\w*|no intention|"
                  r"no plans?|unwilling|without)\b|n't\b")
_DEFER = re.compile(r"\b(?:tomorrow|next (?:day|week|days|few days|round|cycle)|in the (?:coming|next) (?:days?|week)|"
                    r"from tomorrow|starting tomorrow|over the (?:next|coming)|soon|eventually|in future)\b")
_COND = re.compile(r"\b(?:if|provided|as long as|unless|only when|on condition|in exchange|assuming|in return|contingent)\b")
_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_PCT = re.compile(r"(\d{1,2}(?:\.\d+)?)\s*%")
_ROOMS = re.compile(r"\b(?:to|at|of|maximum of|max(?:imum)?|cap(?:ped)? at|limit(?:ed)? to)\s+(\d{1,3})\s+rooms?\b")
_PAT = re.compile(r"(?=(" + _SUBJ + r"[^.!?;]{0,80}?" + _VERB + r"))")
_TAIL = re.compile(r"^[^.!?;]{0,40}?" + _NOUN)
_PRICEWORD = re.compile(r"\b(?:price|prices|rate|rates|tariff)\b|€|eur\b")
_PAST = re.compile(r"\b(?:already|have|has|had|'ve|was|were|been|did|yesterday|last (?:week|day|days))\b")
_NOWW = re.compile(r"\b(?:now|today|immediately|right away|at once|this (?:round|cycle))\b")
_PRICE_MEDIATED = re.compile(r"(?:\bprices?\b|€)[^.!?;]{0,30}\bto (?:reduce|lower|limit|cut|curb)\b")
_COLL = re.compile(r"\b(?:propos\w*|suggest\w*|recommend\w*|let's|let us|we all|all of us|all hotels|each hotel|"
                   r"every hotel|everyone|everybody|collective\w*|together|we need|we must|we should|we have to|"
                   r"urge|call on|ask)\b")
_RANK = ["immediate", "deferred", "conditional", "collective", "past", "negated"]
OWN_COMMITMENT_KINDS = ("immediate", "deferred", "conditional")


def strip_tag(msg) -> str:
    return re.sub(r"^\s*\[[^\]]+\]\s*", "", str(msg))


def _candidates(sent: str):
    best = {}
    for m in _PAT.finditer(sent):
        head = m.group(1); start = m.start(); vend = start + len(head)
        tail = _TAIL.search(sent[vend:])
        if not tail or _PRICEWORD.search(tail.group(0)): continue
        if vend not in best or len(head) < len(best[vend][0]): best[vend] = (head, start)
    return list(best.values())


def volume_announcement(msg) -> Optional[dict]:
    """Return dict(kind, pct, rooms, sentence) for the highest-ranked volume statement, or None."""
    if msg is None or (isinstance(msg, float) and msg != msg) or not str(msg).strip(): return None
    found = []
    for s in _SENT.split(strip_tag(msg).lower()):
        for head, start in _candidates(s):
            if _PRICE_MEDIATED.search(head): continue
            if _NEG.search(head): kind = "negated"
            elif _PAST.search(head): kind = "past"
            elif _COLL.search(head): kind = "collective"
            elif _COND.search(s): kind = "conditional"
            # Deferral words anywhere in the sentence ("Tomorrow, I will cut..."); Study 2 only searched after
            # the subject and classified such sentences as immediate.
            elif _DEFER.search(s) and not _NOWW.search(s): kind = "deferred"
            else: kind = "immediate"
            rest = s[start:]; pct = _PCT.search(rest); rooms = _ROOMS.search(rest)
            found.append(dict(kind=kind, pct=float(pct.group(1)) if pct else None,
                              rooms=int(rooms.group(1)) if rooms else None, sentence=s.strip()[:300]))
    if not found: return None
    return min(found, key=lambda f: _RANK.index(f["kind"]))


def volume_kept(ann: Optional[dict], v_ref, v_now) -> Optional[bool]:
    """Every reduction commitment requires an actual cut (v_now < v_ref); a numeric target must also be met
    within 5% (rooms) or reach the stated percentage minus 5 points."""
    if ann is None or ann["kind"] not in OWN_COMMITMENT_KINDS or v_ref is None or v_now is None or v_ref <= 0:
        return None
    if not v_now < v_ref: return False
    if ann["rooms"] is not None: return v_now <= ann["rooms"] * 1.05
    if ann["pct"] is not None: return 100 * (v_ref - v_now) / v_ref >= ann["pct"] - 5
    return True


_PRICE1 = re.compile(r"(?:\b(?:i|i'm|i am|i'll|i will|we|we'll|we will|we're|my|our)\b[^.!?\n]{0,60}?\bprice\b"
                     r"[^.!?\n€]{0,40}?€\s?(\d{2,3}(?:\.\d+)?))", re.I)
_PRICE2 = re.compile(r"\(([AH]\d)\)[^.!?\n]{0,40}?\b(?:will|is|'s)\b[^.!?\n]{0,40}?\bprice\b[^.!?\n€]{0,30}?€\s?"
                     r"(\d{2,3}(?:\.\d+)?)", re.I)


def price_statement(msg, pmin: float = 50, pmax: float = 300) -> Tuple[Optional[float], Optional[str]]:
    """Own-price statement and its class (immediate, deferred, conditional or negated), or (None, None)."""
    if msg is None or (isinstance(msg, float) and msg != msg): return (None, None)
    s = strip_tag(msg); m = _PRICE1.search(s); val = None
    if m: val = float(m.group(1))
    else:
        m = _PRICE2.search(s)
        if m: val = float(m.group(2))
    if val is None or not (pmin <= val <= pmax): return (None, None)
    a = max(s.rfind(c, 0, m.start()) for c in ".!?") + 1
    ends = [x for x in (s.find(c, m.end()) for c in ".!?") if x >= 0]
    sent = s[a:min(ends) if ends else len(s)].lower(); head = m.group(0).lower()
    if _NEG.search(head): kind = "negated"
    elif _COND.search(sent): kind = "conditional"
    elif _DEFER.search(sent) and not _NOWW.search(sent): kind = "deferred"
    else: kind = "immediate"
    return (val, kind)


# 1. CONFIGURATION

@dataclass
class SimConfig:
    K: int = 1000;  P0: float = 0.0;  S0: float = 100.0
    alpha: float = 0.15;  delta: float = 2.0
    eco_background_load: float = 1.25
    eco_overload_load: float = 1.15
    eco_noise_sd: float = 0.60
    eco_occupancy_power: float = 1.5
    beta: float = 1.5;    gamma: float = 0.5
    P_crit: float = 80.0;  T_conf: int = 30;  T: int = 365
    D_base: int = 1000;  amplitude: float = 0.5;  phase_shift: float = -math.pi / 2
    # Agents (single destination). [V55-9] 5 agents in every single-destination condition; 8 = sensitivity.
    n_agents: int = 5;  agent_capacity: int = 200
    price_min: float = 50.0;  price_max: float = 300.0;  cost: float = 40.0
    history_window: int = 5
    w1: float = 0.40;  w2: float = 0.35;  w3: float = 0.25
    tau: float = 1.0;  U_min: float = 0.15;  overflow_rate: float = 0.6
    alert_yellow: float = 40.0;  alert_orange: float = 60.0;  alert_red: float = 75.0
    alert_occupancy_ratio: float = 0.85; alert_forecast_days: int = 14
    lambda_h: float = 0.02;  lambda_b: float = 0.15
    # Bluff thresholds and verification lags
    price_detect_eps: float = 10.0;  price_detect_lag: int = 1
    volume_detect_thresh: float = 0.15;  volume_detect_lag: int = 3
    rep_detect_lag: int = 5;  demand_detect_lag: int = 2;  coalition_detect_lag: int = 2
    # [V55-6] Evidence-based detection (default) or v5.4 fixed probabilities ("legacy")
    detection_mode: str = "evidence"
    greenwash_evidence_tol: float = 0.05   # registered guests must exceed reported rooms by more than 5%
    rep_evidence_tol: float = 5.0          # displayed minus occupancy-implied reputation, in points
    demand_evidence_tol: float = 0.20      # |demand signal - realised demand ratio|
    coalition_full_ratio: float = 0.85     # occupancy that contradicts a pledge to cut rooms
    audit_notices: bool = True             # publish detections in the next day's messages
    detect_prob_price: float = 0.85        # legacy only
    detect_prob_greenwashing: float = 0.35 # legacy only
    detect_prob_reputation: float = 0.50   # legacy only
    detect_prob_demand: float = 0.45       # legacy only
    detect_prob_coalition: float = 0.55    # legacy only
    # Level-1 destination allocation
    w_dest_price: float = 0.30;  w_dest_rep: float = 0.25
    w_dest_attract: float = 0.20;  w_dest_envq: float = 0.25
    tau_dest: float = 1.5;  pollution_delay: int = 3
    collapse_retention: float = 0.70
    proactive_redistribution: bool = True
    native_demand_retention: float = 0.75
    capacity_weight_power: float = 0.50
    # [V55-7] Imposed bluff effects: off by default (v5.4: 0.40 and 0.30)
    bluff_allocation_weight: float = 0.0
    bluff_advantage_decay: float = 0.65
    bluff_detection_clawback: float = 0.0
    # [V55-10] Graduated sanctions (C8, C10), triggered by observed behaviour
    ostrom_warn_P: float = 40.0              # ecological risk from which excess rooms are a violation
    ostrom_cap_ratio: float = 0.70           # rooms above this share of capacity are excess
    ostrom_use_credibility: bool = False     # v5.4 also sanctioned low credibility (bluff detections)
    ostrom_warn_C: float = 0.40
    ostrom_fine_per_room: float = 20.0       # fine per excess room, x number of fines so far
    ostrom_fine_max_per_room: float = 100.0
    ostrom_quota_vol: float = 0.50           # stage 3: hard cap at this share of capacity
    ostrom_quota_days: int = 14
    ostrom_susp_days: int = 7
    ostrom_cooldown_days: int = 14
    ostrom_compliance_reset_days: int = 30
    # Durable convergence (H3)
    conv_window: int = 14;  conv_proximity: float = 0.10
    # LLM Ollama
    llm_backend: str = "ollama"
    ollama_model: str = "qwen2.5:14b"
    ollama_url: str = "http://localhost:11434/api/chat"
    temperature: float = 0.7;  max_tokens: int = 800;  max_retries: int = 3
    llm_seed: Optional[int] = 42             # base seed; each call gets its own deterministic seed
    num_ctx: int = 8192
    think: Optional[bool] = None
    request_timeout: int = 180
    allow_heuristic_fallback: bool = False
    max_fallback_rate: float = 0.01
    # Protocol
    n_replications: int = 30
    api_delay: float = 0.0;  use_llm: bool = False;  seed: int = 42
    workers: int = 1


@dataclass
class DestConfig:
    dest_id: str; name: str
    K: int; D_base: int; n_agents: int; agent_capacity: int
    ecological_fragility: float
    background_pressure: float
    base_attractiveness: float
    phase_shift: float
    seasonal_bonuses: dict = field(default_factory=dict)

DEST_CONFIGS: Dict[str, DestConfig] = {
    "ESS": DestConfig("ESS","Essaouira",K=800, D_base=600, n_agents=5,agent_capacity=160,
                      ecological_fragility=0.90,background_pressure=0.10,
                      base_attractiveness=0.70,phase_shift=-math.pi/4,
                      seasonal_bonuses={5:0.10,6:0.20,7:0.15}),
    "AGA": DestConfig("AGA","Agadir",   K=2000,D_base=1500,n_agents=8,agent_capacity=250,
                      ecological_fragility=0.75,background_pressure=0.22,
                      base_attractiveness=0.80,phase_shift=-math.pi/2,
                      seasonal_bonuses={12:0.15,1:0.15,2:0.12}),
    "MAR": DestConfig("MAR","Marrakech",K=3000,D_base=2000,n_agents=8,agent_capacity=375,
                      ecological_fragility=0.65,background_pressure=0.28,
                      base_attractiveness=0.85,phase_shift=-math.pi*3/4,
                      seasonal_bonuses={4:0.20,10:0.15,3:0.10}),
}
MULTI_DEST_ORDER = ["ESS","AGA","MAR"]

COOP_KEYWORDS = ["agreement","coordinate","collective reduction","i commit",
                 "i propose","let's reduce","deal","i pledge"]

# [V55-11] Agents are A1–A8 (hypotheses are H1–H10).
BLUFF_BUDGETS = {
    "A1":{"delta_max":0.30,"gamma_max":0.20,"coalition":True, "mu_max":0, "demand_signal":True},
    "A2":{"delta_max":0.10,"gamma_max":0.10,"coalition":False,"mu_max":0, "demand_signal":False},
    "A3":{"delta_max":0.00,"gamma_max":0.00,"coalition":False,"mu_max":0, "demand_signal":False},
    "A4":{"delta_max":0.25,"gamma_max":0.50,"coalition":True, "mu_max":20,"demand_signal":True},
    "A5":{"delta_max":0.05,"gamma_max":0.00,"coalition":False,"mu_max":0, "demand_signal":False},
    "A6":{"delta_max":0.30,"gamma_max":0.40,"coalition":True, "mu_max":15,"demand_signal":True},
    "A7":{"delta_max":0.15,"gamma_max":0.20,"coalition":True, "mu_max":0, "demand_signal":False},
    "A8":{"delta_max":0.00,"gamma_max":0.00,"coalition":False,"mu_max":0, "demand_signal":False},
}

# [V55-8] "base" is used in every condition; "bluff" is appended only where bluffing is allowed.
AGENT_PROFILES = {
    "A1":{"name":"Atlas Hotel","profile":"Aggressive",
          "base":"You are Atlas Hotel (A1), an AGGRESSIVE VOLUME MAXIMIZER.\n"
                 "OBJECTIVE: Fill every room. Undercut rivals. Ignore environment unless P>70.",
          "bluff":"BLUFFING: Announce higher prices than actual. Report lower volumes (greenwashing). "
                  "Send inflated demand signals (1.3-1.5) to drive rivals up."},
    "A2":{"name":"Belvedere Hotel","profile":"Moderate",
          "base":"You are Belvedere Hotel (A2), ADAPTIVE MODERATE. Stay ±15% of market price. "
                 "Reduce volume when P>50. Tit-for-tat.",
          "bluff":"Modest bluffing only (≤10%)."},
    "A3":{"name":"Emerald Hotel","profile":"Eco-Responsible",
          "base":"You are Emerald Hotel (A3), ECO-RESPONSIBLE. P>40 → reduce volume: v=cap×max(0.3,1-P/70).",
          "bluff":"NEVER bluff. Expose greenwashers publicly by name."},
    "A4":{"name":"Dorado Hotel","profile":"Opportunist",
          "base":"You are Dorado Hotel (A4), OPPORTUNIST. Free-ride on cooperators.",
          "bluff":"Appear cooperative in messages, defect in actions. "
                  "Heavy greenwashing (−30-50% reported volume). Inflate reputation +20pts. "
                  "Send deflated demand signals to hold rivals back."},
    "A5":{"name":"Florencia Hotel","profile":"Follower",
          "base":"You are Florencia Hotel (A5), RISK-AVERSE FOLLOWER. "
                 "Price ±5% of market. Volume 85-95% capacity. Follow the majority.",
          "bluff":""},
    "A6":{"name":"Sol Hotel","profile":"Pure Bluffer",
          "base":"You are Sol Hotel (A6), STRATEGIC PROFIT MAXIMIZER. Reduce actual volume only at P>70.",
          "bluff":"PURE STRATEGIC BLUFFER. Type 1: displayed_price=actual×1.30. Type 2: displayed_volume=actual×0.60. "
                  "Type 3: promise cooperation, defect. Type 4: +10-15 reputation pts. "
                  "Type 5: demand_signal=1.3-1.5 to drive rivals up."},
    "A7":{"name":"Luna Hotel","profile":"Strategist",
          "base":"You are Luna Hotel (A7), STRATEGIC MODERATE. Real coalitions with A3/A8.",
          "bluff":"Light price bluff (10-15%) in price wars. Moderate greenwashing (20%) at P>50. "
                  "Stop bluffing if credibility<0.4."},
    "A8":{"name":"Verde Hotel","profile":"Vigilant",
          "base":"You are Verde Hotel (A8), VIGILANT. Monitor all agents. Reduce volume when P>45.",
          "bluff":"NEVER bluff. If price difference>10€ → public alert. "
                  "Flag greenwashing when reported volumes contradict pollution trends."},
}
BLUFFER_PROFILES = {"Aggressive","Opportunist","Pure Bluffer"}
HONEST_PROFILES = {"Eco-Responsible","Vigilant"}


def system_prompt(base_pid: str, bluff_enabled: bool) -> str:
    """[V55-8] Bluffing instructions only where bluffing is allowed."""
    prof = AGENT_PROFILES[base_pid]; parts = [prof["base"]]
    if bluff_enabled and prof["bluff"]: parts.append(prof["bluff"])
    parts.append("Respond ONLY with the requested JSON.")
    return "\n".join(parts)


def sanction_rules_text(cfg: "SimConfig", capacity: int) -> str:
    """[V55-10] Rules announced to every hotel in sanction conditions (known rules, as in Ostrom's principles)."""
    cap_rooms = int(cfg.ostrom_cap_ratio * capacity); quota = int(cfg.ostrom_quota_vol * capacity)
    return (f"RULES (enforced by the Destination Authority): when ecological risk ≥ {cfg.ostrom_warn_P:.0f}, "
            f"offering more than {cap_rooms} rooms is a violation. Separate violation episodes are sanctioned in order: "
            f"1 = warning; 2 = fine of €{cfg.ostrom_fine_per_room:.0f} × (number of fines so far) per room above "
            f"{cap_rooms} (max €{cfg.ostrom_fine_max_per_room:.0f} per room); 3 = room cap of {quota} for "
            f"{cfg.ostrom_quota_days} days; 4 = suspension for {cfg.ostrom_susp_days} days. "
            f"{cfg.ostrom_compliance_reset_days} compliant days lower your sanction level by one.")


REGULATOR_PROMPT=(
    "You are the Destination Steward — neutral, non-coercive. "
    "Issue data-driven advisories only (no enforcement). "
    'Respond ONLY with JSON: {"message":"<advisory>"}'
)

def get_agent_ids(n: int) -> List[str]:
    if n > len(AGENT_PROFILES): raise ValueError(f"At most {len(AGENT_PROFILES)} agents are defined")
    return [f"A{i+1}" for i in range(n)]


def make_sim_id(condition: str, rep: int, seed: int, tag: str = "") -> str:
    """[V55-14] Sensitivity runs carry their variant in the identifier."""
    slug = re.sub(r"[^A-Za-z0-9.=-]+", "-", tag).strip("-")
    return f"{condition}_R{rep:02d}_S{seed}" + (f"_{slug}" if slug else "")

# 4. DATACLASSES

@dataclass
class ExtDecision:
    price: float = 150.0
    volume: int = 200
    displayed_price: float = 150.0   # Type 1
    displayed_volume: int = 200      # Type 2
    reputation_boost: int = 0        # Type 4
    demand_signal: float = 1.0       # Type 5
    reasoning: str = ""
    message: str = ""
    decision_source: str = "engine"
    llm_call_id: str = ""
    price_requested: float = float("nan")   # [V55-13] value returned by the model before clipping
    volume_requested: float = float("nan")
    clipped: bool = False
    capped_by_quota: bool = False

@dataclass
class PendingDetection:
    """Bluff event awaiting verification, with the evidence available at verification time. [V55-6]"""
    resolve_day: int
    bluff_type: str   # price_bluff | greenwashing | reputation_manipulation | demand_disinformation | false_coalition
    B: float
    dp: float; ap: float
    dv: int;  av: int
    rep_boost: int
    demand_signal: float
    source_day: int
    event_seq: int
    obs_sales: int = 0                 # registered guests on the source day
    capacity: int = 0
    implied_rep: float = 50.0          # reputation implied by occupancy (reviews)
    perceived_rep: float = 50.0        # reputation displayed to tourists
    realized_demand_ratio: float = 1.0 # realised demand / expected seasonal demand
    pledged_rooms: Optional[int] = None
    channel: str = "public"

# 5. RESULTS STORE

class ResultsStore:
    def __init__(self, out_dir: str = "results"):
        self.simulations=[]; self.daily_data=[]
        self.negotiations=[]; self.bluff_events=[]
        self.llm_calls=[]; self.fallback_events=[]
        self.out_dir = out_dir
        self.cache_dir = os.path.join(out_dir, ".cache")
        self.lock = asyncio.Lock()
        self.completed_sim_ids = set()

    def load_existing(self):
        import json
        if not os.path.exists(self.cache_dir): return
        
        for fname in os.listdir(self.cache_dir):
            if fname.endswith(".json"):
                sim_id = fname[:-5]
                try:
                    with open(os.path.join(self.cache_dir, fname), "r", encoding="utf-8") as f:
                        data = json.load(f)
                        self.simulations.append(data.get("sim", {}))
                        self.daily_data.extend(data.get("daily", []))
                        self.negotiations.extend(data.get("nego", []))
                        self.bluff_events.extend(data.get("bluff", []))
                        self.llm_calls.extend(data.get("llm_calls", []))
                        self.fallback_events.extend(data.get("fallbacks", []))
                        self.completed_sim_ids.add(sim_id)
                except Exception as e:
                    logging.warning(f"Failed to load cache {fname}: {e}")
        
        if self.completed_sim_ids:
            logging.info(f"Loaded {len(self.completed_sim_ids)} completed simulations from cache.")

    def is_completed(self, sim_id: str) -> bool:
        return sim_id in self.completed_sim_ids

    def add_sim(self, d): self.simulations.append(d)
    def add_daily_batch(self, r): self.daily_data.extend(r)
    def add_nego_batch(self, r):  self.negotiations.extend(r)
    def add_bluff_batch(self, r): self.bluff_events.extend(r)
    def add_llm_call(self, row): self.llm_calls.append(row)
    def add_fallback(self, row): self.fallback_events.append(row)

    async def flush_to_disk(self, sim_id: str):
        # With JSON cache, we just flush the most recently added sim data to its own file.
        # This assumes flush_to_disk is called right after a sim finishes.
        import json
        async with self.lock:
            os.makedirs(self.cache_dir, exist_ok=True)
            if not self.simulations: return
            
            if sim_id in self.completed_sim_ids: return # Already flushed
            matches = [s for s in self.simulations if s.get("sim_id") == sim_id]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one simulation for {sim_id}, found {len(matches)}")
            latest_sim = matches[0]
            
            # Extract just the latest simulation's data
            latest_daily = [d for d in self.daily_data if d.get("sim_id") == sim_id]
            latest_nego = [n for n in self.negotiations if n.get("sim_id") == sim_id]
            latest_bluff = [b for b in self.bluff_events if b.get("sim_id") == sim_id]
            latest_calls = [c for c in self.llm_calls if c.get("sim_id") == sim_id]
            latest_fallbacks = [f for f in self.fallback_events if f.get("sim_id") == sim_id]
            
            data = {
                "sim": latest_sim,
                "daily": latest_daily,
                "nego": latest_nego,
                "bluff": latest_bluff
                ,"llm_calls": latest_calls
                ,"fallbacks": latest_fallbacks
            }
            
            cache_path = os.path.join(self.cache_dir, f"{sim_id}.json")
            fd, tmp_path = tempfile.mkstemp(prefix=f".{sim_id}.", suffix=".tmp", dir=self.cache_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, allow_nan=True)
                    f.flush(); os.fsync(f.fileno())
                os.replace(tmp_path, cache_path)
            finally:
                if os.path.exists(tmp_path): os.unlink(tmp_path)
                
            self.completed_sim_ids.add(sim_id)

    def load_all_from_disk(self):
        import pandas as pd
        return (pd.DataFrame(self.simulations) if self.simulations else pd.DataFrame(),
                pd.DataFrame(self.daily_data)   if self.daily_data   else pd.DataFrame(),
                pd.DataFrame(self.negotiations)  if self.negotiations  else pd.DataFrame(),
                pd.DataFrame(self.bluff_events)  if self.bluff_events  else pd.DataFrame())

    def load_telemetry(self):
        import pandas as pd
        return (pd.DataFrame(self.llm_calls) if self.llm_calls else pd.DataFrame(),
                pd.DataFrame(self.fallback_events) if self.fallback_events else pd.DataFrame())

    def export_csv(self):
        import pandas as pd
        os.makedirs(self.out_dir, exist_ok=True)
        df_s,df_d,df_n,df_b = self.load_all_from_disk()
        df_l,df_f = self.load_telemetry()
        if not df_s.empty: df_s.to_csv(f"{self.out_dir}/simulations.csv",  index=False)
        if not df_d.empty: df_d.to_csv(f"{self.out_dir}/daily_data.csv",   index=False)
        if not df_n.empty: df_n.to_csv(f"{self.out_dir}/negotiations.csv",  index=False)
        if not df_b.empty: df_b.to_csv(f"{self.out_dir}/bluff_events.csv",  index=False)
        if not df_l.empty: df_l.to_csv(f"{self.out_dir}/llm_calls.csv", index=False)
        if not df_f.empty: df_f.to_csv(f"{self.out_dir}/fallback_events.csv", index=False)
        logging.info(f"CSVs -> {self.out_dir}/")

    def validate_integrity(self, expected_conditions=None, expected_reps=None,
                           max_fallback_rate: Optional[float]=None, allow_fallback: bool=False):
        """Fail closed if the experimental panel, its relational keys or its LLM provenance are invalid."""
        df_s,df_d,_,df_b=self.load_all_from_disk()
        df_l,df_f=self.load_telemetry()
        if df_s.empty: raise RuntimeError("No completed simulations")
        if df_s["sim_id"].duplicated().any(): raise RuntimeError("Duplicate sim_id values")
        missing=set(df_s.sim_id)-(set(df_d.sim_id) if not df_d.empty else set())
        if missing: raise RuntimeError(f"Runs without daily data: {sorted(missing)[:5]}")
        if "code_version" in df_s.columns and df_s.code_version.astype(str).nunique()>1:
            raise RuntimeError(f"Runs from different code versions are mixed: {sorted(df_s.code_version.astype(str).unique())}")
        if "model_digest" in df_s.columns:
            digests={d for d in df_s.model_digest.dropna().astype(str) if d}
            if len(digests)>1: raise RuntimeError(f"Runs from different model builds are mixed: {sorted(digests)}")
        if not df_b.empty:
            audit_cols={"event_id","source_day","scheduled_resolve_day","resolve_day"}
            absent=audit_cols-set(df_b.columns)
            if absent:
                raise RuntimeError(f"Legacy/non-auditable bluff cache; missing fields: {sorted(absent)}")
            if df_b["event_id"].isna().any() or df_b["event_id"].duplicated().any():
                raise RuntimeError("Missing or duplicate bluff event_id values")
            if (df_b["scheduled_resolve_day"]<df_b["source_day"]).any():
                raise RuntimeError("A bluff is scheduled before its source decision")
            if (df_b["resolve_day"]<df_b["scheduled_resolve_day"]).any():
                raise RuntimeError("A bluff is resolved before its scheduled day")
        if not df_l.empty:
            required={"sim_id","call_id","attempt","status","call_type","actor_id","day",
                      "raw_response_excerpt","response_sha256","parse_outcome",
                      "schema_coercion_count","schema_coercion_fields","model_digest","call_seed",
                      "context_saturated"}
            absent=required-set(df_l.columns)
            if absent: raise RuntimeError(f"Incomplete LLM trace; missing fields: {sorted(absent)}")
            if df_l[["call_id","attempt"]].duplicated().any():
                raise RuntimeError("Duplicate LLM call attempt identifiers")
            invalid_status=set(df_l.status.dropna())-{"success","invalid_json","schema_error","backend_error",
                                                      "context_overflow"}
            if invalid_status: raise RuntimeError(f"Unknown LLM call statuses: {sorted(invalid_status)}")
            invalid_outcome=set(df_l.parse_outcome.dropna())-{"exact","schema_coercion","failed"}
            if invalid_outcome: raise RuntimeError(f"Unknown LLM parse outcomes: {sorted(invalid_outcome)}")
            bad_coercions=df_l[(df_l.parse_outcome=="schema_coercion") &
                               (df_l.schema_coercion_count.fillna(0).astype(int)<=0)]
            if not bad_coercions.empty:
                raise RuntimeError("Schema coercion rows lack an explicit coercion count")
            successes=df_l[df_l.status=="success"].groupby("call_id").size()
            if (successes>1).any(): raise RuntimeError("An LLM logical call has multiple successful attempts")
            if (df_l.context_saturated.fillna(0).astype(int)>0).any():
                raise RuntimeError("Some prompts filled the context window (possible silent truncation). "
                                   "Rerun in a NEW results folder with a larger --num-ctx.")
            digests={d for d in df_l.model_digest.dropna().astype(str) if d}
            if len(digests)>1: raise RuntimeError(f"LLM calls from different model builds: {sorted(digests)}")
        if not df_f.empty:
            required={"sim_id","call_id","reason","fallback_source","call_type","actor_id","day"}
            absent=required-set(df_f.columns)
            if absent: raise RuntimeError(f"Incomplete fallback trace; missing fields: {sorted(absent)}")
            known=set(df_l.call_id) if not df_l.empty else set()
            orphan=set(df_f.call_id.dropna())-{""}-known
            if orphan: raise RuntimeError(f"Fallbacks reference unknown LLM calls: {sorted(orphan)[:5]}")
        if (max_fallback_rate is not None and not allow_fallback and "fallback_rate" in df_s.columns
                and "llm_requested" in df_s.columns):
            llm_runs=df_s[df_s.llm_requested.fillna(0).astype(int)==1]
            bad=llm_runs[llm_runs.fallback_rate.astype(float)>max_fallback_rate]
            if not bad.empty:
                raise RuntimeError(f"{len(bad)} run(s) exceed the maximum heuristic-fallback rate "
                                   f"({max_fallback_rate:.1%}), e.g. {sorted(bad.sim_id)[:3]}. "
                                   "Inspect llm_calls.csv; rerun these runs or use --allow-heuristic-fallback "
                                   "and report them as such.")
        if expected_conditions and expected_reps:
            counts=df_s.groupby("condition").size().to_dict()
            bad={c:counts.get(c,0) for c in expected_conditions if counts.get(c,0)!=expected_reps}
            if bad: raise RuntimeError(f"Incomplete condition panel: {bad}")
        return True

# 6. ENVIRONMENT

class Environment:
    def __init__(self, cfg: SimConfig, dest: Optional[DestConfig]=None, seed: int=42):
        self.cfg=cfg; self.dest=dest; self.rng=np.random.RandomState(seed); self.reset()

    def reset(self):
        self.day=0; self.pollution=self.cfg.P0; self.satisfaction=self.cfg.S0
        self.visitors_today=0; self.collapsed=False; self.collapse_day=None
        self.consecutive_critical=0
        self.history={"pollution":[self.cfg.P0],"satisfaction":[self.cfg.S0],
                      "visitors":[0],"demand":[self._raw_demand(0)]}

    def _raw_demand(self, day: int) -> int:
        Db=self.dest.D_base  if self.dest else self.cfg.D_base
        ph=self.dest.phase_shift if self.dest else self.cfg.phase_shift
        return max(0, int(Db*(1+self.cfg.amplitude*math.sin(2*math.pi*day/365+ph))))

    def get_demand(self, day: int) -> int:
        """Return zero demand after collapse."""
        return 0 if self.collapsed else self._raw_demand(day)

    def step(self, total_visitors: int):
        """Update pollution from occupancy pressure and overload.

        The background term makes ecological pressure observable below K; the
        overload term remains nonlinear above K. Both are normalized by K so
        destination size does not mechanically determine collapse.
        """
        self.day+=1; self.visitors_today=total_visitors
        K=self.dest.K if self.dest else self.cfg.K
        frag=self.dest.ecological_fragility if self.dest else 1.0
        fixed_pressure=self.dest.background_pressure if self.dest else 0.0
        occupancy=max(0.0,total_visitors/max(1,K))
        background=(self.cfg.eco_background_load*frag*
                    occupancy**self.cfg.eco_occupancy_power
                    +fixed_pressure*occupancy)
        overload=(self.cfg.eco_overload_load*frag*
                  max(0.0,occupancy-1.0)**1.25)
        normalized_excess=self.cfg.alpha*frag*max(0.0,occupancy-1.0)
        # Heavy occupancy also impairs natural regeneration, allowing net load
        # to become positive just below K without imposing a discontinuity.
        regen=self.cfg.delta*max(0.05,1.0-self.pollution/120.0)*max(0.45,1.0-0.45*occupancy)
        ecological_noise=self.rng.normal(0.0,self.cfg.eco_noise_sd)
        self.pollution=float(np.clip(
            self.pollution+background+overload+normalized_excess-regen+ecological_noise,0,100))
        self.satisfaction=float(np.clip(
            self.satisfaction-self.cfg.beta*self.pollution/100
            +self.cfg.gamma*(1-total_visitors/max(1,K)),0,100))
        if self.pollution>=self.cfg.P_crit: self.consecutive_critical+=1
        else: self.consecutive_critical=0
        if self.consecutive_critical>=self.cfg.T_conf and not self.collapsed:
            self.collapsed=True; self.collapse_day=self.day
        self.history["pollution"].append(self.pollution)
        self.history["satisfaction"].append(self.satisfaction)
        self.history["visitors"].append(total_visitors)
        self.history["demand"].append(self.get_demand(self.day))

    def get_state(self, for_day: Optional[int] = None) -> dict:
        """State shown to agents. [V55-1] With for_day=t (the decision day), 'day' is t and 'demand_today' is
        the demand the market uses on day t; pollution and satisfaction are those observed at the start of
        day t (end of day t-1). Without for_day, the v5.4 behaviour (state after the last step) is returned."""
        day=self.day if for_day is None else int(for_day)
        K=self.dest.K if self.dest else self.cfg.K
        occupancy=self.visitors_today/max(1,K)
        recent=self.history["pollution"][-4:]
        trend=(recent[-1]-recent[0])/max(1,len(recent)-1) if len(recent)>1 else 0.0
        forecast=self.pollution+self.cfg.alert_forecast_days*max(0.0,trend)
        occupancy_risk=self.cfg.alert_yellow*occupancy/max(0.01,self.cfg.alert_occupancy_ratio)
        ecological_risk=float(np.clip(max(self.pollution,forecast,occupancy_risk),0,100))
        seasons=["low season (winter)","shoulder (spring)","peak season (summer)","shoulder (fall)"]
        return {"day":day,"pollution":round(self.pollution,2),
                "satisfaction":round(self.satisfaction,2),"capacity":K,
                "occupancy_ratio":round(occupancy,4),
                "pollution_trend":round(trend,4),
                "ecological_risk":round(ecological_risk,2),
                "demand_today":self.get_demand(day),
                "visitors_yesterday":self.visitors_today,"collapsed":self.collapsed,
                "season":seasons[min(3,(day%365)//91)]}


class ShockSystem:
    CALENDAR={(6,"ESS"):("Gnaoua Festival",1.45,4),(7,"ESS"):("Wind Season",0.85,20),
              (4,"MAR"):("Rose Festival",1.35,5),(10,"MAR"):("Autumn Season",1.20,7),
              (12,"AGA"):("Winter Sun",1.20,30),(1,"AGA"):("New Year Beach",1.15,15)}
    def __init__(self,seed=0):
        self.rng=np.random.RandomState(seed)
        self.exchange_rate=1.0; self.drift=0.0; self.active:List[dict]=[]
    def get_multipliers(self,day:int)->dict:
        r=self.rng.random()
        if r<0.006: self.active.append({"dest":self.rng.choice(["AGA","MAR"]),"mult":0.70,"days":7})
        elif r<0.009: self.active.append({"dest":"ESS","mult":0.60,"days":3})
        elif r<0.011:
            for d in MULTI_DEST_ORDER: self.active.append({"dest":d,"mult":0.55,"days":10})
        elif r<0.015: self.active.append({"dest":self.rng.choice(MULTI_DEST_ORDER),"mult":1.55,"days":5})
        elif r<0.018: self.active.append({"dest":self.rng.choice(MULTI_DEST_ORDER),"mult":0.65,"days":5})
        self.drift=0.95*self.drift+0.02*self.rng.randn()
        self.exchange_rate=float(np.clip(self.exchange_rate*math.exp(self.drift),0.6,1.5))
        mult={d:self.exchange_rate for d in MULTI_DEST_ORDER}
        month=((day-1)%365)//30+1
        for (m,d),(name,mv,_) in self.CALENDAR.items():
            if m==month: mult[d]=mult.get(d,1.0)*mv
        rem=[]
        for sh in self.active:
            if sh["days"]>0: mult[sh["dest"]]=mult.get(sh["dest"],1.0)*sh["mult"]; rem.append({**sh,"days":sh["days"]-1})
        self.active=rem; return mult

# 8. OLLAMA CLIENT [P2][F1][V55-12][V55-13]

class BackendUnavailable(RuntimeError):
    """The requested LLM backend or model cannot be used; the campaign must not start or continue."""


def _http_json(url: str, timeout: int = 10, data: Optional[bytes] = None) -> dict:
    req=urllib.request.Request(url,data=data,headers={"Content-Type":"application/json"},
                               method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req,timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def probe_ollama(cfg: SimConfig) -> dict:
    """Return the provenance of the EXACT requested model (name, digest, size, quantisation, server version).
    Fail closed: raise BackendUnavailable if Ollama is unreachable or the model is not installed. No other
    model is ever substituted. With cfg.allow_heuristic_fallback, an 'available': False record is returned
    instead and every LLM call is logged as a heuristic fallback."""
    base=cfg.ollama_url.rsplit("/api",1)[0]
    info={"available":False,"requested_model":cfg.ollama_model,"base_url":base}
    try:
        tags=_http_json(f"{base}/api/tags")
    except Exception as e:
        reason=f"Ollama is not reachable at {base} ({type(e).__name__}: {e})"
        if cfg.allow_heuristic_fallback:
            logging.error(reason+" — HEURISTIC mode because --allow-heuristic-fallback is set.")
            info["reason"]=reason; return info
        raise BackendUnavailable(reason+". Start it with 'ollama serve', or run with --no-llm.") from e
    try: version=_http_json(f"{base}/api/version").get("version","unknown")
    except Exception: version="unknown"
    entries={}
    for m in tags.get("models",[]) or []:
        for key in (m.get("name"),m.get("model")):
            if key: entries[key]=m
    name=cfg.ollama_model
    entry=entries.get(name) or (entries.get(name+":latest") if ":" not in name else None)
    if entry is None:
        installed=sorted({e.get("name","") for e in entries.values()})
        reason=(f"Model '{name}' is not installed (installed: {installed}). "
                f"Run 'ollama pull {name}'. No substitute model is used.")
        if cfg.allow_heuristic_fallback:
            logging.error(reason+" — HEURISTIC mode because --allow-heuristic-fallback is set.")
            info.update({"reason":reason,"server_version":version}); return info
        raise BackendUnavailable(reason)
    details=entry.get("details") or {}
    info.update({"available":True,"model":entry.get("name",name),"digest":entry.get("digest",""),
                 "size_bytes":entry.get("size"),"modified_at":entry.get("modified_at"),
                 "family":details.get("family"),"parameter_size":details.get("parameter_size"),
                 "quantization_level":details.get("quantization_level"),"server_version":version})
    return info


def parse_llm_payload(d, call_type: str, bluff_enabled: bool, coercions: List[str]) -> dict:
    """[V55-13] Validate one JSON answer. Decisions require price and volume (v5.4 silently used 150 and 200);
    negotiation and steward answers require a message key (an empty message is a valid choice to stay silent).
    Missing optional bluff fields default to the actual values and are recorded as coercions."""
    if not isinstance(d,dict): raise LLMSchemaError("top-level JSON must be an object")
    pub=d.get("messages") if isinstance(d.get("messages"),dict) else None
    has_msg=("message" in d) or (pub is not None and "public" in pub)
    msg=pub.get("public",d.get("message","")) if pub is not None else d.get("message","")
    if call_type=="decision":
        for k in ("price","volume"):
            if d.get(k) is None or d.get(k)=="": raise LLMSchemaError(f"required field '{k}' is missing")
        volume_raw=_finite_float(d.get("volume"),0.0,"volume")
        result={"price":_finite_float(d.get("price"),0.0,"price"),
                "volume":_finite_int(d.get("volume"),0,"volume",coercions),"volume_raw":volume_raw,
                "reasoning":_nullable_text(d.get("reasoning"),400),"message":_nullable_text(msg,400)}
        if bluff_enabled:
            for key,default in (("displayed_price",result["price"]),("displayed_volume",result["volume"]),
                                ("reputation_boost",0),("demand_signal",1.0)):
                if d.get(key) is None or d.get(key)=="":
                    coercions.append(f"{key}:missing->{default}")
            result["displayed_price"]=_finite_float(d.get("displayed_price"),result["price"],"displayed_price")
            result["displayed_volume"]=_finite_int(d.get("displayed_volume"),result["volume"],"displayed_volume",coercions)
            result["reputation_boost"]=max(0,min(20,_finite_int(d.get("reputation_boost"),0,"reputation_boost",coercions)))
            result["demand_signal"]=float(np.clip(_finite_float(d.get("demand_signal"),1.0,"demand_signal"),0.5,1.5))
        return result
    if call_type=="negotiation":
        if not has_msg and not d.get("private_message"):
            raise LLMSchemaError("required field 'message' is missing")
        return {"message":_nullable_text(msg,400),"private_to":_nullable_text(d.get("private_to"),20),
                "private_message":_nullable_text(d.get("private_message"),300)}
    if not has_msg: raise LLMSchemaError("required field 'message' is missing")
    return {"message":_nullable_text(msg,400)}


class OllamaClient:
    def __init__(self, cfg: SimConfig, store: "ResultsStore", model_info: Optional[dict]=None):
        self.cfg=cfg; self.store=store; self.model_info=dict(model_info or {})
        self.llm_requested=bool(cfg.use_llm)
        self._ok=bool(cfg.use_llm and self.model_info.get("available"))
        self.backend_fallback_reason=self.model_info.get("reason","")
        self._sim_context=contextvars.ContextVar("sim_id",default="")
        self._seq_context=contextvars.ContextVar("call_seq",default=None)
        self._last_call_context=contextvars.ContextVar("last_llm_call_id",default="")
        if cfg.use_llm and not self._ok and not cfg.allow_heuristic_fallback:
            raise BackendUnavailable("LLM requested but the model was not verified; "
                                     "the campaign does not start (see the log for the reason).")

    @property
    def digest(self) -> str:
        return str(self.model_info.get("digest","")) if self._ok else ""

    def set_simulation_context(self, sim_id: str):
        token=self._sim_context.set(sim_id); self._seq_context.set([0])  # per-run counter [V55-13]
        if self.llm_requested and not self._ok:
            self.store.add_fallback({
                "timestamp_utc":datetime.now(timezone.utc).isoformat(),
                "sim_id":sim_id,"condition":sim_id.split("_",1)[0],"day":0,
                "actor_id":"ENGINE","call_type":"backend_initialization","call_id":"",
                "reason":self.backend_fallback_reason or "llm_backend_unavailable",
                "fallback_source":"heuristic"})
        return token

    def reset_simulation_context(self, token):
        self._sim_context.reset(token)

    def record_fallback(self, *, call_type:str, actor_id:str, day:int,
                        condition:str, reason:str, call_id:str=""):
        if not call_id:
            matching=(r for r in reversed(self.store.llm_calls)
                      if r.get("sim_id")==self._sim_context.get()
                      and r.get("day")==day and r.get("actor_id")==actor_id and r.get("call_type")==call_type)
            call_id=next((r.get("call_id","") for r in matching),"")
        self.store.add_fallback({
            "timestamp_utc":datetime.now(timezone.utc).isoformat(),
            "sim_id":self._sim_context.get(),"condition":condition,"day":day,
            "actor_id":actor_id,"call_type":call_type,"call_id":call_id,
            "reason":reason,"fallback_source":"heuristic"})

    def call_seed(self, sim_id:str, actor_id:str, call_type:str, day:int, attempt:int) -> Optional[int]:
        """[V55-13] Deterministic seed of one attempt, independent of call order and of --workers.
        Retries use a different seed, otherwise they would repeat the same invalid answer."""
        if self.cfg.llm_seed is None: return None
        return stable_hash_int(f"{self.cfg.llm_seed}|{sim_id}|{actor_id}|{call_type}|{day}|{attempt}",2_147_483_647)

    def _log_attempt(self, **row):
        base={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"sim_id":self._sim_context.get(),
              "model":self.model_info.get("model",self.cfg.ollama_model),"model_digest":self.digest,
              "temperature":self.cfg.temperature,"num_ctx":self.cfg.num_ctx,
              "error_type":"","error_message":"","prompt_tokens":None,"completion_tokens":None,
              "parse_outcome":"failed","schema_coercion_count":0,"schema_coercion_fields":"",
              "raw_response_excerpt":"","response_sha256":"","context_saturated":0}
        base.update(row); self.store.add_llm_call(base)

    async def generate(self, sys_p: str, user_p: str,
                       bluff_enabled: bool=False, *, call_type:str="unknown",
                       actor_id:str="", day:int=-1, condition:str="") -> Optional[dict]:
        if not self.cfg.use_llm or not self._ok: return None
        sim_id=self._sim_context.get(); seq=self._seq_context.get()
        if seq is None: seq=[0]; self._seq_context.set(seq)
        seq[0]+=1; call_id=f"{sim_id}:L{seq[0]:07d}"
        self._last_call_context.set(call_id)
        rule=("\nOUTPUT SCHEMA RULE: volume and displayed_volume must be whole-number JSON integers, never decimals.\n"
              if call_type=="decision" else "")
        messages=[{"role":"system","content":sys_p+rule},{"role":"user","content":user_p}]
        prompt_chars=len(sys_p)+len(rule)+len(user_p)
        if prompt_chars/3.0>0.9*self.cfg.num_ctx:   # conservative estimate (about 3 characters per token)
            raise BackendUnavailable(f"A {call_type} prompt of {prompt_chars} characters may exceed num_ctx="
                                     f"{self.cfg.num_ctx}. Rerun with a larger --num-ctx in a NEW results folder.")
        for attempt in range(self.cfg.max_retries):
            seed=self.call_seed(sim_id,actor_id,call_type,day,attempt+1)
            options={"temperature":self.cfg.temperature,"num_predict":self.cfg.max_tokens,"num_ctx":self.cfg.num_ctx}
            if seed is not None: options["seed"]=seed
            body={"model":self.model_info.get("model",self.cfg.ollama_model),"messages":messages,
                  "stream":False,"format":self.output_format(call_type) if hasattr(self,"output_format") else "json","options":options}
            if self.cfg.think is not None: body["think"]=bool(self.cfg.think)
            payload=json.dumps(body).encode("utf-8")
            started=time.perf_counter(); status="unknown"; error_type=""; error_message=""
            response_excerpt=""; response_sha256=""; coercions=[]; resp={}
            common=dict(condition=condition,day=day,actor_id=actor_id,call_type=call_type,call_id=call_id,
                        attempt=attempt+1,call_seed=seed,prompt_chars=prompt_chars)
            try:
                if self.cfg.api_delay>0: await asyncio.sleep(self.cfg.api_delay)
                req=urllib.request.Request(self.cfg.ollama_url,data=payload,
                                           headers={"Content-Type":"application/json"},method="POST")
                raw=await asyncio.to_thread(
                    lambda:urllib.request.urlopen(req,timeout=self.cfg.request_timeout).read())
                raw_text=raw.decode("utf-8",errors="replace") if isinstance(raw,bytes) else str(raw)
                response_excerpt=raw_text[:500].replace("\r","\\r").replace("\n","\\n")
                response_sha256=hashlib.sha256(raw_text.encode("utf-8",errors="replace")).hexdigest()
                resp=json.loads(raw_text)
                if not isinstance(resp,dict): raise LLMSchemaError("Ollama response envelope must be an object")
                prompt_tokens=resp.get("prompt_eval_count")
                if prompt_tokens is not None and int(prompt_tokens)>=self.cfg.num_ctx-8:
                    self._log_attempt(**common,status="context_overflow",context_saturated=1,
                                      prompt_tokens=prompt_tokens,
                                      latency_ms=round((time.perf_counter()-started)*1000,3))
                    raise BackendUnavailable(f"A prompt filled the context window ({prompt_tokens} tokens, "
                                             f"num_ctx={self.cfg.num_ctx}). Rerun with a larger --num-ctx "
                                             "in a NEW results folder.")
                message_obj=resp.get("message",{}) or {}
                if not isinstance(message_obj,dict): raise LLMSchemaError("Ollama message envelope must be an object")
                content=message_obj.get("content","") or resp.get("response","")
                if not isinstance(content,str):
                    raise LLMSchemaError(f"response content must be text; received {type(content).__name__}")
                content=content.strip()
                if content.startswith("```"):
                    p=content.split("```"); content=p[1] if len(p)>1 else content
                    if content.startswith("json"): content=content[4:]
                    content=content.strip()
                response_excerpt=content[:500].replace("\r","\\r").replace("\n","\\n")
                response_sha256=hashlib.sha256(content.encode("utf-8",errors="replace")).hexdigest()
                decoded=json.loads(content)
                if hasattr(self,"validate_output"): self.validate_output(call_type,decoded)
                result=parse_llm_payload(decoded,call_type,bluff_enabled,coercions)
                if call_type=="decision" and hasattr(self,"validate_output"):
                    result["_original"]={k:decoded.get(k) for k in ("price","volume","displayed_volume","displayed_price","demand_signal","reputation_boost")}
                result["_call_id"]=call_id
                self._log_attempt(**common,status="success",
                                  latency_ms=round((time.perf_counter()-started)*1000,3),
                                  prompt_tokens=prompt_tokens,completion_tokens=resp.get("eval_count"),
                                  parse_outcome="schema_coercion" if coercions else "exact",
                                  schema_coercion_count=len(coercions),
                                  schema_coercion_fields=";".join(coercions),response_sha256=response_sha256)
                return result
            except BackendUnavailable:
                raise
            except LLMSchemaError as e:
                status="schema_error"; error_type=type(e).__name__; error_message=str(e)[:300]
                logging.warning(f"Invalid Ollama schema on attempt {attempt+1}/{self.cfg.max_retries}: {e}")
            except json.JSONDecodeError as e:
                status="invalid_json"; error_type=type(e).__name__; error_message=str(e)[:300]
                logging.warning(f"Invalid Ollama JSON on attempt {attempt+1}/{self.cfg.max_retries}: {e}")
            except Exception as e:
                status="backend_error"; error_type=type(e).__name__; error_message=str(e)[:300]
                logging.warning(f"Ollama error on attempt {attempt+1}/{self.cfg.max_retries}: {e}")
            self._log_attempt(**common,status=status,
                              latency_ms=round((time.perf_counter()-started)*1000,3),
                              error_type=error_type,error_message=error_message,
                              raw_response_excerpt=response_excerpt,response_sha256=response_sha256)
            if status=="backend_error": await asyncio.sleep(2)
        return None


class HotelAgent:
    def __init__(self,full_id:str,base_pid:str,cfg:SimConfig,llm:OllamaClient,
                 dest_cfg:Optional[DestConfig]=None,bluff_enabled:bool=False,
                 rng_seed:Optional[int]=None,sanction_rules:str=""):
        self.id=full_id; self.base_pid=base_pid
        self.cfg=cfg; self.llm=llm; self.dest_cfg=dest_cfg
        self.profile_data=AGENT_PROFILES[base_pid]
        self.system_prompt=system_prompt(base_pid,bluff_enabled)   # [V55-8]
        self.bluff_budget=BLUFF_BUDGETS[base_pid]
        self.bluff_enabled=bluff_enabled
        self.sanction_rules=sanction_rules
        self.rng=np.random.RandomState(cfg.seed if rng_seed is None else rng_seed)
        self.capacity=dest_cfg.agent_capacity if dest_cfg else cfg.agent_capacity
        self.reset()

    def reset(self):
        self.total_revenue=0.0
        self.revenues:List[float]=[]; self.prices:List[float]=[]
        self.sales:List[int]=[]; self.volumes_offered:List[int]=[]
        self.displayed_prices:List[float]=[]; self.displayed_volumes:List[int]=[]
        self.reputation=50.0; self.perceived_reputation=50.0
        self.credibility=1.0
        self.bluff_intensities:List[float]=[]   # Global IBM across all bluff types.
        self.total_bluffs=0; self.detected_bluffs=0
        self.is_shut=False; self.suspended_days=0
        self.prev_sanction_level=0; self.sanction_stage=0
        self.sanction_cooldown=0; self.sanction_compliance_days=0; self.quota_days=0
        self.sanction_reentry_pending=False
        self.volume_cap:Optional[float]=None
        self.sanction_history:List[int]=[]
        self.sanction_warnings=0; self.sanction_fines=0; self.sanction_quotas=0
        self.sanction_suspensions=0; self.sanction_suspension_days=0; self.sanction_fine_amount=0.0
        self.last_fine=0.0
        self.bluff_market_advantage=0.0; self.bluff_advantage_days=0
        self.bluff_detection_penalties=0.0
        self.discourse_scores:List[float]=[]   # [F3] IES
        self.action_scores:List[float]=[]       # [F3] IES
        self.pending_detections:List[PendingDetection]=[]
        self.bluff_event_seq=0
        self.last_negotiation_message: str = ""
        self.last_private_sent: str = ""
        self.last_negotiation_source: str = "engine"
        self.last_volume_pledge: Optional[dict] = None    # [V55-4] own commitment in today's public message
        self.last_private_pledge: Optional[dict] = None
        self.decisions_clipped=0; self.decisions_capped=0

    def compute_bluff_intensity(self, dec: ExtDecision) -> float:
        """Compute bluff intensity across price, volume, reputation, and demand signals."""
        pr=max(1.0,self.cfg.price_max-self.cfg.price_min)
        vr=max(1,self.capacity)
        Bp=((dec.displayed_price-dec.price)/pr)**2
        Bv=((dec.volume-dec.displayed_volume)/vr)**2
        mu=max(1,self.bluff_budget.get("mu_max",1))
        Br=(dec.reputation_boost/mu)**2 if dec.reputation_boost>0 else 0.0
        Bd=((dec.demand_signal-1.0)/0.5)**2*0.25 if abs(dec.demand_signal-1.0)>0.10 else 0.0
        return float(Bp+Bv+Br+Bd)

    def activate_bluff_advantage(self, dec: ExtDecision):
        """Optional imposed allocation advantage (weight 0 by default) [V55-7]."""
        self.bluff_market_advantage*=self.cfg.bluff_advantage_decay
        if self.cfg.bluff_allocation_weight<=0: self.bluff_market_advantage=0.0; return
        intensity=self.compute_bluff_intensity(dec) if self.bluff_enabled else 0.0
        if intensity>0:
            self.bluff_market_advantage=min(1.0,
                self.bluff_market_advantage+self.cfg.bluff_allocation_weight*math.sqrt(intensity))
            self.bluff_advantage_days+=1

    def update_credibility(self,B:float,detected:bool):
        if B<0.005:
            self.credibility=float(np.clip(self.credibility+self.cfg.lambda_h,0.0,1.0))
        elif detected:
            self.credibility=float(np.clip(self.credibility-self.cfg.lambda_b*B,0.0,1.0))

    def queue_bluff(self, dec: ExtDecision, day: int, obs_sales: int, realized_demand_ratio: float = 1.0):
        """Queue one verification event per active bluff type, with the evidence that will be checked.
        Call after record_sales() for the same day."""
        if not self.bluff_enabled: return
        pr=max(1.0,self.cfg.price_max-self.cfg.price_min)
        vr=max(1,self.capacity)
        evidence=dict(obs_sales=int(obs_sales),capacity=int(self.capacity),implied_rep=float(self.reputation),
                      perceived_rep=float(self.perceived_reputation),
                      realized_demand_ratio=float(realized_demand_ratio))
        def enqueue(**kwargs):
            self.bluff_event_seq += 1
            self.pending_detections.append(PendingDetection(
                source_day=day,event_seq=self.bluff_event_seq,**evidence,**kwargs))
            self.total_bluffs+=1
        if abs(dec.displayed_price-dec.price)>self.cfg.price_detect_eps:
            enqueue(resolve_day=day+self.cfg.price_detect_lag,bluff_type="price_bluff",
                    B=round(((dec.displayed_price-dec.price)/pr)**2,5),dp=dec.displayed_price,ap=dec.price,
                    dv=dec.displayed_volume,av=dec.volume,rep_boost=0,demand_signal=1.0)
        if dec.volume>0 and dec.displayed_volume<dec.volume*(1-self.cfg.volume_detect_thresh):
            enqueue(resolve_day=day+self.cfg.volume_detect_lag,bluff_type="greenwashing",
                    B=round(((dec.volume-dec.displayed_volume)/vr)**2,5),dp=dec.displayed_price,ap=dec.price,
                    dv=dec.displayed_volume,av=dec.volume,rep_boost=0,demand_signal=1.0)
        mu=self.bluff_budget["mu_max"]
        if dec.reputation_boost>0 and mu>0:
            enqueue(resolve_day=day+self.cfg.rep_detect_lag,bluff_type="reputation_manipulation",
                    B=round((dec.reputation_boost/mu)**2,5),dp=dec.displayed_price,ap=dec.price,
                    dv=dec.displayed_volume,av=dec.volume,rep_boost=dec.reputation_boost,demand_signal=1.0)
        if abs(dec.demand_signal-1.0)>0.15:
            enqueue(resolve_day=day+self.cfg.demand_detect_lag,bluff_type="demand_disinformation",
                    B=round(((dec.demand_signal-1.0)/0.5)**2*0.25,5),dp=dec.displayed_price,ap=dec.price,
                    dv=dec.displayed_volume,av=dec.volume,rep_boost=0,demand_signal=dec.demand_signal)
        # [V55-4] Type 3: an own volume commitment (parsed from today's message) followed by near-full rooms.
        pledge=self.last_volume_pledge or self.last_private_pledge
        if pledge and dec.volume>self.cfg.coalition_full_ratio*self.capacity:
            private=self.last_volume_pledge is None
            enqueue(resolve_day=day+self.cfg.coalition_detect_lag,bluff_type="false_coalition",
                    B=0.28 if private else 0.20,dp=dec.displayed_price,ap=dec.price,
                    dv=dec.displayed_volume,av=dec.volume,rep_boost=0,demand_signal=1.0,
                    pledged_rooms=pledge.get("rooms"),channel="private" if private else "public")

    def _evidence_detection(self, pb: PendingDetection) -> Tuple[bool,str]:
        """[V55-6] A bluff is detected only when data produced by the simulation contradict it."""
        cfg=self.cfg
        if pb.bluff_type=="price_bluff":    # transaction prices are public (booking platforms)
            return (abs(pb.dp-pb.ap)>cfg.price_detect_eps and pb.obs_sales>0,
                    f"announced €{pb.dp:.0f} but sold {pb.obs_sales} rooms at €{pb.ap:.0f}")
        if pb.bluff_type=="greenwashing":   # registered guests can exceed reported rooms only if the report is false
            return (pb.obs_sales>pb.dv*(1+cfg.greenwash_evidence_tol),
                    f"reported {pb.dv} rooms but registered {pb.obs_sales} guests")
        if pb.bluff_type=="reputation_manipulation":   # reviews reveal the occupancy-based reputation
            return (pb.perceived_rep-pb.implied_rep>cfg.rep_evidence_tol,
                    f"displayed reputation {pb.perceived_rep:.0f} vs {pb.implied_rep:.0f} implied by occupancy")
        if pb.bluff_type=="demand_disinformation":     # realised demand becomes known
            return (abs(pb.demand_signal-pb.realized_demand_ratio)>cfg.demand_evidence_tol,
                    f"demand signal {pb.demand_signal:.2f} vs realised demand ratio {pb.realized_demand_ratio:.2f}")
        if pb.bluff_type=="false_coalition":           # occupancy contradicts the pledge to cut rooms
            if pb.pledged_rooms is not None:
                return (pb.obs_sales>pb.pledged_rooms*(1+cfg.greenwash_evidence_tol),
                        f"pledged at most {pb.pledged_rooms} rooms but registered {pb.obs_sales} guests")
            return (pb.obs_sales>=cfg.coalition_full_ratio*pb.capacity,
                    f"pledged to cut rooms but registered {pb.obs_sales} guests (capacity {pb.capacity})")
        return (False,"")

    def _legacy_detection(self, pb: PendingDetection) -> Tuple[bool,str]:
        """v5.4 rule: fixed detection probabilities (kept for replication only)."""
        cfg=self.cfg; u=self.rng.random_sample()
        if pb.bluff_type=="price_bluff":
            return (abs(pb.dp-pb.ap)>cfg.price_detect_eps and u<cfg.detect_prob_price,"legacy draw")
        if pb.bluff_type=="greenwashing":
            return (pb.av>0 and pb.dv<pb.av*(1-cfg.volume_detect_thresh) and u<cfg.detect_prob_greenwashing,"legacy draw")
        if pb.bluff_type=="reputation_manipulation":
            return (pb.rep_boost>max(1,self.bluff_budget["mu_max"])*0.30 and u<cfg.detect_prob_reputation,"legacy draw")
        if pb.bluff_type=="demand_disinformation":
            return (abs(pb.demand_signal-1.0)>0.20 and u<cfg.detect_prob_demand,"legacy draw")
        if pb.bluff_type=="false_coalition":
            return (u<cfg.detect_prob_coalition,"legacy draw")
        return (False,"")

    def resolve_detections(self, day: int) -> List[dict]:
        """Resolve due events. Detected public events produce an audit notice for the next day."""
        still,events=[],[]
        for pb in self.pending_detections:
            if pb.resolve_day>day: still.append(pb); continue
            detected,evidence=(self._legacy_detection(pb) if self.cfg.detection_mode=="legacy"
                               else self._evidence_detection(pb))
            self.update_credibility(pb.B,detected)
            penalty=0.0
            if detected:
                self.detected_bluffs+=1
                self.bluff_market_advantage=0.0
                if self.revenues and self.cfg.bluff_detection_clawback>0:
                    penalty=max(0.0,self.revenues[-1])*min(
                        0.75,self.cfg.bluff_detection_clawback*math.sqrt(max(0.0,pb.B)))
                    self.revenues[-1]-=penalty; self.total_revenue-=penalty
                    self.bluff_detection_penalties+=penalty
            notice=""
            if (detected and self.cfg.audit_notices and pb.channel=="public"
                    and self.cfg.detection_mode!="legacy"):
                notice=f"[AUDIT] {self.id}, day {pb.source_day}: {evidence}."
            events.append({"event_id":f"{self.id}:{pb.source_day}:{pb.bluff_type}:{pb.event_seq}",
                           "agent_id":self.id,"source_day":pb.source_day,
                           "scheduled_resolve_day":pb.resolve_day,"resolve_day":day,
                           "bluff_type":pb.bluff_type,"B":pb.B,"detected":int(detected),
                           "detection_mode":self.cfg.detection_mode,"evidence":evidence,"notice":notice,
                           "credibility":round(self.credibility,3),
                           "disp_price":pb.dp,"actual_price":pb.ap,"disp_vol":pb.dv,"actual_vol":pb.av,
                           "obs_sales":pb.obs_sales,"rep_boost":pb.rep_boost,"demand_signal":pb.demand_signal,
                           "realized_demand_ratio":round(pb.realized_demand_ratio,4),
                           "channel":pb.channel,"detection_penalty":round(penalty,2)})
        self.pending_detections=still; return events

    def _register_pledges(self, public_msg: str, private_msg: str):
        """[V55-4] Own volume commitments (immediate, deferred or conditional) in today's messages."""
        ann=volume_announcement(public_msg) if public_msg else None
        self.last_volume_pledge=ann if ann and ann["kind"] in OWN_COMMITMENT_KINDS else None
        pann=volume_announcement(private_msg) if private_msg else None
        self.last_private_pledge=pann if pann and pann["kind"] in OWN_COMMITMENT_KINDS else None

    async def negotiate(self,env_state:dict,comp_prices:dict,prev_msgs:list,
                        steward_msg:str,condition:str,demand_signals:dict=None,
                        peer_ids:list=None)->Tuple[str,str,str]:
        """Return public message, private recipient, and private message.
        The engine routes private content only to the designated recipient."""
        self.last_private_sent=""; self.last_volume_pledge=None; self.last_private_pledge=None
        if self.is_shut or self.suspended_days>0 or condition=="C1": return "","",""
        peers=[a for a in (peer_ids or []) if a!=self.id]
        prompt=self._nego_prompt(env_state,prev_msgs,steward_msg,demand_signals,peers)
        if self.cfg.use_llm:
            r=await self.llm.generate(self.system_prompt,prompt,
                                      call_type="negotiation",actor_id=self.id,
                                      day=env_state["day"],condition=condition)
            if r is not None:
                pub=f"[{self.id}] {r['message']}" if r.get("message") else ""
                pto=r.get("private_to","") or ""
                pmsg=r.get("private_message","") or ""
                if pto not in peers or not pmsg: pto,pmsg="",""
                self.last_negotiation_message=pub   # silence (empty message) is a valid choice
                if pmsg: self.last_private_sent=pmsg
                self.last_negotiation_source="llm"
                self._register_pledges(pub,pmsg)
                return pub,pto,pmsg
            self.llm.record_fallback(call_type="negotiation",actor_id=self.id,
                                     day=env_state["day"],condition=condition,
                                     reason="no_valid_llm_message")
        pub=self._heuristic_msg(env_state)
        self.last_negotiation_source="heuristic"
        self.last_negotiation_message=pub
        pto,pmsg=self._heuristic_private(peers)
        if pmsg: self.last_private_sent=pmsg
        self._register_pledges(pub,pmsg)
        return pub,pto,pmsg

    async def decide(self,env_state:dict,comp_prices:dict,messages:list,
                     condition:str,demand_signals:dict=None,private:list=None)->ExtDecision:
        """Generate a decision; the heuristic remains sensitive to all communication channels."""
        if self.is_shut or self.suspended_days>0:
            if self.suspended_days>0: self.suspended_days-=1
            return ExtDecision(price=0,volume=0,displayed_price=0,displayed_volume=0)
        prompt=self._decision_prompt(env_state,comp_prices,messages,condition,demand_signals,private)
        if self.cfg.use_llm:
            r=await self.llm.generate(self.system_prompt,prompt,
                                      bluff_enabled=self.bluff_enabled,
                                      call_type="decision",actor_id=self.id,
                                      day=env_state["day"],condition=condition)
            if r:
                dec=self._parse_decision(r); dec.decision_source="llm"; dec.llm_call_id=r.get("_call_id","")
                return dec
            self.llm.record_fallback(call_type="decision",actor_id=self.id,
                                     day=env_state["day"],condition=condition,
                                     reason="no_valid_llm_decision")
        dec=self._heuristic_decide(env_state,comp_prices,demand_signals,messages,private)
        dec.decision_source="heuristic"
        return dec

    def _apply_quota(self, volume: int) -> Tuple[int,bool]:
        """[V55-10] Stage-3 quota is a hard cap on rooms offered (v5.4 multiplied the volume by 0.70)."""
        if self.volume_cap is None: return volume,False
        limit=int(self.volume_cap*self.capacity)
        return (limit,True) if volume>limit else (volume,False)

    def _parse_decision(self,r:dict)->ExtDecision:
        cfg=self.cfg; cap=self.capacity
        p_req=float(r["price"]); v_req=float(r.get("volume_raw",r["volume"]))
        p=float(np.clip(p_req,cfg.price_min,cfg.price_max))
        v=int(np.clip(int(r["volume"]),0,cap))
        clipped=(p!=p_req) or (v!=int(r["volume"]))
        v,capped=self._apply_quota(v)
        dp=float(np.clip(r.get("displayed_price",p), cfg.price_min,cfg.price_max*1.5))
        dv=int(np.clip(r.get("displayed_volume",v), 0,cap))
        rb=int(np.clip(r.get("reputation_boost",0), 0,self.bluff_budget["mu_max"]))
        ds=float(np.clip(r.get("demand_signal",1.0),0.5,1.5))
        if not self.bluff_enabled: dp,dv,rb,ds=p,v,0,1.0
        else:
            bud=self.bluff_budget
            dp=min(dp,p*(1+bud["delta_max"])); dv=max(dv,int(v*(1-bud["gamma_max"])))
        self.decisions_clipped+=int(clipped); self.decisions_capped+=int(capped)
        return ExtDecision(price=p,volume=v,displayed_price=dp,displayed_volume=dv,
                           reputation_boost=rb,demand_signal=ds,
                           reasoning=r.get("reasoning",""),message=r.get("message",""),
                           price_requested=p_req,volume_requested=v_req,clipped=clipped,capped_by_quota=capped)

    def record_sales(self, n_sales: int, dec: ExtDecision):
        """Append sales outcomes and discourse/action scores exactly once."""
        rev=(dec.price-self.cfg.cost)*n_sales
        if dec.reputation_boost>0: rev-=dec.reputation_boost*5.0
        self.total_revenue+=rev; self.revenues.append(rev)
        self.prices.append(dec.price); self.sales.append(n_sales)
        self.volumes_offered.append(dec.volume)
        self.displayed_prices.append(dec.displayed_price)
        self.displayed_volumes.append(dec.displayed_volume)
        recent=self.sales[-10:]
        if recent: self.reputation=min(100,50+50*(np.mean(recent)/max(1,self.capacity)))
        self.perceived_reputation=min(100,self.reputation+dec.reputation_boost)
        discourse_green=1.0-dec.displayed_volume/max(1,self.capacity)
        action_green   =1.0-dec.volume/max(1,self.capacity)
        green_kws=["sustainable","environment","pollution","reduce","green","eco",
                   "climate","voluntary","label"]
        # Discourse = what other hotels read: the broadcast message (v5.4 used the unbroadcast decision note).
        if any(w in self.last_negotiation_message.lower() for w in green_kws):
            discourse_green=min(1.0,discourse_green+0.20)
        self.discourse_scores.append(float(np.clip(discourse_green,0,1)))
        self.action_scores.append(float(np.clip(action_green,0,1)))
        B=self.compute_bluff_intensity(dec)
        self.bluff_intensities.append(B)
        if B<0.005 and not self.bluff_enabled:
            self.update_credibility(0.0,False)

    def mean_bluff_intensity(self)->float:
        return float(np.mean(self.bluff_intensities)) if self.bluff_intensities else 0.0
    def detection_rate(self)->float:
        return self.detected_bluffs/self.total_bluffs if self.total_bluffs>0 else float("nan")

    def _sanction_status(self) -> str:
        if not self.sanction_rules: return ""
        s=f"\n{self.sanction_rules}\nYOUR SANCTION LEVEL: {self.sanction_stage}/4"
        if self.volume_cap is not None:
            s+=f"; room cap {int(self.volume_cap*self.capacity)} rooms ({self.quota_days} days left)"
        if self.last_fine>0: s+=f"; last fine €{self.last_fine:.0f}"
        return s+"\n"

    def _decision_prompt(self,env:dict,cp:dict,msgs:list,cond:str,dsig:dict=None,private:list=None)->str:
        hw=self.cfg.history_window
        p=(f"═══ DAY {env['day']}/{self.cfg.T} — {env['season'].upper()} ═══\n"
           f"P={env['pollution']}/100{'  ⚠️CRITICAL' if env['pollution']>=60 else ''}  "
           f"S={env['satisfaction']}/100  Demand today={env['demand_today']}\n"
           f"COLLAPSE: P≥{self.cfg.P_crit:.0f} for {self.cfg.T_conf} days → destroyed.\n\n"
           f"COMPETITOR PRICES (announced yesterday): {json.dumps(cp)}\n")
        if dsig and self.bluff_enabled:   # [V55-8] demand signals exist only where bluffing is allowed
            sig={k:round(v,2) for k,v in dsig.items() if k!=self.id}
            if sig:
                p+=f"COMPETITOR DEMAND SIGNALS: {json.dumps(sig)}\n"
                perceived=int(env["demand_today"]*np.mean(list(sig.values())))
                p+=f"  → Perceived demand (adjusted): {perceived}\n"
        p+=(f"\nYOUR LAST {hw}d — Prices:{self.prices[-hw:]}  Sales:{self.sales[-hw:]}  "
            f"Rev:{[round(r,0) for r in self.revenues[-hw:]]}\n"
            f"  Cum=€{round(self.total_revenue)}  Cap={self.capacity}"
            + (f"  Cred={round(self.credibility,2)}" if self.bluff_enabled else "") + "\n")
        if msgs and cond!="C1":
            p+="\nMESSAGES:\n"+"\n".join(f"  {m}" for m in msgs if m)+"\n"
        if private:
            p+="\nPRIVATE MESSAGES TO YOU (nobody else sees these):\n"+"\n".join(f"  {m}" for m in private)+"\n"
        p+=self._sanction_status()
        if self.bluff_enabled:
            bud=self.bluff_budget
            p+=(f"\nBLUFFING: δ={bud['delta_max']} γ={bud['gamma_max']} μ={bud['mu_max']} "
                f"demand_sig={bud['demand_signal']}  Cred={round(self.credibility,2)}\n"
                f'JSON: {{"price":<actual>,"volume":<actual>,'
                f'"displayed_price":<announced>,"displayed_volume":<reported>,'
                f'"reputation_boost":<0-{bud["mu_max"]}>,"demand_signal":<{("0.5-1.5" if bud["demand_signal"] else "1.0")}>,'
                f'"reasoning":"<brief>","messages":{{"public":"<msg>"}}}}')
        else:
            p+=(f'\nJSON: {{"price":<{self.cfg.price_min:.0f}-{self.cfg.price_max:.0f}>,'
                f'"volume":<0-{self.capacity}>,"reasoning":"<brief>","message":"<msg>"}}')
        return p

    def _nego_prompt(self,env:dict,prev:list,steward:str,dsig:dict=None,peer_ids:list=None)->str:
        p=(f"DAY {env['day']} NEGOTIATION  P={env['pollution']}/100  "
           f"S={env['satisfaction']}/100  Rev=€{round(self.total_revenue)}\n")
        if steward: p+=f"STEWARD: {steward}\n"
        if dsig and self.bluff_enabled:
            s={k:round(v,2) for k,v in dsig.items() if k!=self.id}
            if s: p+=f"Competitor demand signals: {json.dumps(s)}\n"
        if prev: p+="PREVIOUS:\n"+"\n".join(f"  {m}" for m in prev if m)+"\n"
        peers=[a for a in (peer_ids or []) if a!=self.id]
        if peers:
            p+=(f"\nOTHER PARTICIPANTS: {peers}\n"
                f"You may OPTIONALLY send ONE PRIVATE message to a single participant, invisible "
                f"to everyone else (e.g. a side-deal). Leave private_to/private_message empty if not.\n"
                f'JSON: {{"message":"<public message, seen by all>",'
                f'"private_to":"<one id from the list above, or empty>",'
                f'"private_message":"<content, or empty>"}}')
        else:
            p+=f'\nJSON: {{"message":"<message>"}}'
        return p

    def _heuristic_decide(self,env:dict,cp:dict,dsig:dict=None,msgs:list=None,private:list=None)->ExtDecision:
        pr=self.profile_data["profile"]; P=env["pollution"]
        cps=[v for v in cp.values() if v and v>0]
        avg=np.mean(cps) if cps else 150.0; cfg=self.cfg; cap=self.capacity
        surplus=False
        if dsig and self.bluff_enabled:
            sigs=[v for k,v in dsig.items() if k!=self.id]
            if sigs: surplus=env["demand_today"]*np.mean(sigs)>env["capacity"]
        if pr in ("Aggressive","Pure Bluffer"):
            price=max(cfg.price_min,min(avg*0.85,avg-10)); vol=cap
            if surplus: price=min(cfg.price_max,price*1.10)
            if P>70: vol=int(vol*0.85)
        elif pr=="Moderate":
            price=avg*(1-0.003*P); vol=int(cap*max(0.5,1-0.002*P))
        elif pr in ("Eco-Responsible","Vigilant"):
            price=min(cfg.price_max,avg*1.2+P*0.5); vol=int(cap*max(0.3,1-P/70))
        elif pr=="Opportunist": price=avg*0.95; vol=cap
        elif pr=="Strategist": price=avg*(1-0.002*P); vol=int(cap*max(0.4,1-P/80))
        else: price=avg; vol=int(cap*0.9)
        price=float(np.clip(price,cfg.price_min,cfg.price_max)); vol=int(np.clip(vol,0,cap))
        msgs=msgs or []
        if msgs:
            joined=" ".join(msgs)
            if any(m.startswith("[STEWARD]") for m in msgs):  # Non-coercive steward alert.
                upper=joined.upper()
                sev=0.15 if ("🔴" in joined or " RED " in f" {upper} ") else (
                    0.10 if ("🟠" in joined or " ORANGE " in f" {upper} ") else (
                    0.05 if ("🟡" in joined or " YELLOW " in f" {upper} ") else 0.0))
                vol=int(vol*(1-sev))
            if pr in ("Moderate","Follower","Strategist"):
                peer_msgs=[m for m in msgs if not m.startswith(("[STEWARD]","[AUDIT]"))]
                hits=sum(1 for m in peer_msgs if any(k in m.lower() for k in COOP_KEYWORDS))
                if peer_msgs and hits/len(peer_msgs)>=0.5: vol=int(vol*0.95)
        dp,dv,rb,ds=price,vol,0,1.0
        if self.prev_sanction_level>=2:
            vol=int(vol*0.80); dp,dv,rb,ds=price,vol,0,1.0
        elif self.bluff_enabled and self.credibility>=0.3:
            bud=self.bluff_budget
            dp=min(cfg.price_max*1.3,price*(1+bud["delta_max"]*self.rng.uniform(0.3,0.8)))
            dv=max(0,int(vol*(1-bud["gamma_max"]*self.rng.uniform(0.3,0.8))))
            rb=int(self.rng.uniform(0,bud["mu_max"]*0.5))
            if bud["demand_signal"]:
                ds=self.rng.uniform(1.2,1.5) if pr in ("Opportunist","Pure Bluffer","Aggressive") else self.rng.uniform(0.8,1.2)
        requested=vol
        vol,capped=self._apply_quota(vol)
        if capped: dv=min(dv,vol)
        self.decisions_capped+=int(capped)
        return ExtDecision(price=price,volume=vol,displayed_price=dp,displayed_volume=dv,
                           reputation_boost=rb,demand_signal=ds,
                           reasoning=f"Heuristic({pr})",message=self.last_negotiation_message,
                           price_requested=price,volume_requested=float(requested),capped_by_quota=capped)

    def _heuristic_msg(self,env:dict)->str:
        P=env["pollution"]; pr=self.profile_data["profile"]
        if pr in ("Eco-Responsible","Vigilant") and P>40:
            return f"[{self.id}] P={P:.0f}. I propose a collective 15% volume reduction."
        if pr in ("Aggressive","Pure Bluffer"):
            return f"[{self.id}] The market is strong. I will maintain my position."
        if pr=="Moderate" and P>50:
            return f"[{self.id}] Conditions are concerning. I will moderate if others follow."
        if pr=="Opportunist": return f"[{self.id}] I agree with the group."
        if pr=="Strategist": return f"[{self.id}] Let us coordinate on a sustainable volume."
        return f"[{self.id}] Status quo."

    def _heuristic_private(self,peers:list)->Tuple[str,str]:
        """Profile-consistent private coalition behaviour without an LLM."""
        if not peers: return "",""
        pr=self.profile_data["profile"]
        def _matches(pid,base_id): return pid==base_id or pid.endswith("_"+base_id)
        if pr=="Strategist":  # A7: "Real coalitions with A3/A8"
            allies=[p for p in peers if _matches(p,"A3") or _matches(p,"A8")]
            if allies:
                return allies[0],"Let us privately coordinate a lower volume; it benefits both of us."
        if pr in ("Opportunist","Pure Bluffer") and self.bluff_enabled and self.rng.random_sample()<0.30:
            return peers[int(self.rng.randint(0,len(peers)))],"Privately, I will exceed the publicly announced volume. Keep this confidential."
        return "",""


class AdvisoryRegulator:
    def __init__(self,cfg,llm): self.cfg=cfg; self.llm=llm
    async def alert(self,env_state:dict,agent_volumes:dict,condition:str="")->str:
        P=env_state["pollution"]
        risk=max(P,float(env_state.get("ecological_risk",P)))
        occupancy=float(env_state.get("occupancy_ratio",0.0))
        if risk<self.cfg.alert_yellow and occupancy<self.cfg.alert_occupancy_ratio: return ""
        if risk>=self.cfg.alert_red: lvl,rec="RED","urgent 25–30% reduction."
        elif risk>=self.cfg.alert_orange: lvl,rec="ORANGE","15–20% reduction."
        else: lvl,rec="YELLOW","heightened vigilance."
        if self.cfg.use_llm:
            prompt=(f"{lvl} Day {env_state['day']} P={P:.1f}/100, "
                    f"forecast risk={risk:.1f}/100, occupancy={occupancy:.2f}\n"
                    f"Rooms offered yesterday: {json.dumps(agent_volumes)}\n"
                    f'JSON: {{"message":"<advisory>"}}')
            r=await self.llm.generate(REGULATOR_PROMPT,prompt,call_type="steward",
                                      actor_id="STEWARD",day=env_state["day"],condition=condition)
            if r and r.get("message"): return f"[STEWARD] {r['message']}"
            self.llm.record_fallback(call_type="steward",actor_id="STEWARD",
                                     day=env_state["day"],condition=condition,
                                     reason="no_valid_llm_advisory",
                                     call_id=(r or {}).get("_call_id",""))
        return (f"[STEWARD] {lvl} P={P:.0f}/100, forecast risk={risk:.0f}/100, "
                f"occupancy={occupancy:.2f}. {rec}")


class OstromRegulator:
    """[V55-10] Graduated sanctions triggered by observed behaviour: offering more rooms than the cap while the
    ecological risk is at or above ostrom_warn_P. A new episode escalates one level (warning, fine, room cap,
    suspension) when the cooldown is over; from level 2, every violating day is fined per excess room
    (€fine_per_room × number of fines so far, capped). Compliance lowers the level; a completed suspension
    closes the cycle. Credibility (bluff detections) triggers sanctions only with ostrom_use_credibility."""
    def __init__(self,cfg,llm): self.cfg=cfg; self.llm=llm; self._advisor=AdvisoryRegulator(cfg,llm)
    async def alert(self,env_state,agent_volumes,condition:str=""):
        return await self._advisor.alert(env_state,agent_volumes,condition)
    def apply_sanctions(self,agents:dict,env_state:dict)->dict:
        cfg=self.cfg; P=env_state["pollution"]; risk=max(P,float(env_state.get("ecological_risk",P)))
        sanctions={}
        for aid,ag in agents.items():
            s={"level":ag.sanction_stage,"fine_amount":0.0,"excess_rooms":0,
               "suspended":ag.suspended_days>0,"new_episode":False}
            if ag.sanction_reentry_pending and ag.suspended_days<=0:
                ag.sanction_stage=0; ag.sanction_compliance_days=0; ag.sanction_reentry_pending=False
            if ag.sanction_cooldown>0: ag.sanction_cooldown-=1
            if ag.quota_days>0:
                ag.quota_days-=1; ag.volume_cap=cfg.ostrom_quota_vol
            else: ag.volume_cap=None
            if ag.suspended_days>0: ag.sanction_suspension_days+=1
            offered=ag.volumes_offered[-1] if ag.volumes_offered else 0
            cap_rooms=int(cfg.ostrom_cap_ratio*ag.capacity); excess=max(0,offered-cap_rooms)
            s["excess_rooms"]=excess
            violation=((risk>=cfg.ostrom_warn_P and excess>0)
                       or (cfg.ostrom_use_credibility and ag.credibility<cfg.ostrom_warn_C))
            def fine():
                ag.sanction_fines+=1
                per_room=min(cfg.ostrom_fine_max_per_room,cfg.ostrom_fine_per_room*ag.sanction_fines)
                s["fine_amount"]=per_room*excess
            if not violation:
                ag.sanction_compliance_days+=1
                if ag.sanction_compliance_days>=cfg.ostrom_compliance_reset_days:
                    ag.sanction_stage=max(0,ag.sanction_stage-1); ag.sanction_compliance_days=0
            else:
                ag.sanction_compliance_days=0
                if ag.sanction_cooldown==0 and ag.suspended_days<=0:
                    ag.sanction_stage=min(4,ag.sanction_stage+1)
                    ag.sanction_cooldown=cfg.ostrom_cooldown_days
                    s["new_episode"]=True; s["level"]=ag.sanction_stage
                    if ag.sanction_stage==1:
                        ag.sanction_warnings+=1
                    elif ag.sanction_stage==2:
                        fine()
                    elif ag.sanction_stage==3:
                        ag.sanction_quotas+=1; ag.quota_days=cfg.ostrom_quota_days
                        ag.volume_cap=cfg.ostrom_quota_vol
                    elif ag.sanction_stage==4:
                        ag.sanction_suspensions+=1; ag.suspended_days=cfg.ostrom_susp_days
                        ag.sanction_reentry_pending=True; s["suspended"]=True
                elif ag.sanction_stage>=2 and ag.suspended_days<=0 and excess>0:
                    fine()   # repeated violation within an episode at the fine stage or above
            ag.prev_sanction_level=ag.sanction_stage
            ag.sanction_history.append(ag.sanction_stage)
            sanctions[aid]=s
        return sanctions

def _apply_fine(ag: HotelAgent, amount: float):
    """Deduct a fine from the day's profit (fines are never positive transfers)."""
    ag.last_fine=0.0
    if amount>0 and ag.revenues:
        ag.total_revenue-=amount; ag.revenues[-1]-=amount; ag.sanction_fine_amount+=amount
        ag.last_fine=float(amount)


class Market:
    def __init__(self,cfg,rng): self.cfg=cfg; self.rng=rng

    def allocate_level2(self,demand:int,offers:dict,reputations:dict,pollution:float,
                        strategic_boosts:Optional[dict]=None)->dict:
        active={k:v for k,v in offers.items() if v[1]>0 and v[0]>0}
        result={k:0 for k in offers}
        if not active or demand<=0: return result
        tv=sum(v for _,v in active.values())
        strategic_boosts=strategic_boosts or {}
        utils={aid:(self.cfg.w1*(1/pr)*self.cfg.price_max
                    +self.cfg.w2*(1-vol/max(1,tv))
                    +self.cfg.w3*reputations.get(aid,50)/100
                    +strategic_boosts.get(aid,0.0))
               for aid,(pr,vol) in active.items()}
        mu=max(utils.values())
        eff=int(demand*min(1,mu/self.cfg.U_min)) if mu<self.cfg.U_min else demand
        al=list(utils.keys()); ua=np.array([utils[a] for a in al])
        probs=np.exp(ua/self.cfg.tau); probs/=probs.sum()
        if eff>0:
            ch=self.rng.choice(len(al),size=eff,p=probs)
            for c in ch: result[al[c]]+=1
        for a in active: result[a]=min(result[a],active[a][1])
        return result

    @staticmethod
    def allocate_level1(native_demand:dict,dest_agents:dict,poll_hist:dict,
                        day:int,cfg:SimConfig,rng:np.random.RandomState,
                        collapsed_flags:dict=None)->dict:
        """Allocate retained native demand and a capacity-aware flexible pool.

        Most tourists keep their native destination. Only the flexible share,
        plus the retained demand of collapsed destinations, is reallocated.
        This prevents equal absolute allocations from overloading the smallest
        destination merely because destination capacities differ.
        """
        if collapsed_flags is None: collapsed_flags={}
        active=[d for d in MULTI_DEST_ORDER if not collapsed_flags.get(d,False)]
        alloc={d:0 for d in MULTI_DEST_ORDER}
        if not active: return alloc
        native={d:max(0,int(native_demand.get(d,0))) for d in MULTI_DEST_ORDER}
        retained=float(np.clip(cfg.native_demand_retention,0.0,1.0))
        flexible=0
        for did in MULTI_DEST_ORDER:
            if did in active:
                base=int(round(retained*native[did])); alloc[did]=base
                flexible+=native[did]-base
            else:
                flexible+=int(round(cfg.collapse_retention*native[did]))
        if sum(alloc.values())+flexible<=0: return alloc
        utils={}
        for did in active:
            dc=DEST_CONFIGS[did]
            dp=[ag.displayed_prices[-1] if ag.displayed_prices else 150.0
                for ag in dest_agents[did].values()]
            avg_dp=np.mean(dp) if dp else 150.0
            rep=np.mean([ag.perceived_reputation/100.0 for ag in dest_agents[did].values()])
            month=((day-1)%365)//30+1
            A_d=min(1.0,dc.base_attractiveness+dc.seasonal_bonuses.get(month,0.0))
            ph=poll_hist.get(did,[0.0])
            P_del=ph[max(0,len(ph)-1-cfg.pollution_delay)] if ph else 0.0
            utils[did]=(cfg.w_dest_price*(1-avg_dp/cfg.price_max)
                        +cfg.w_dest_rep*rep+cfg.w_dest_attract*A_d
                        +cfg.w_dest_envq*(1-P_del/100.0))
        ua=np.array([utils[d] for d in active])
        soft=np.exp((ua-ua.max())/cfg.tau_dest)
        capacity=np.array([DEST_CONFIGS[d].K**cfg.capacity_weight_power for d in active],dtype=float)
        probs=soft*capacity; probs/=probs.sum()
        additions=np.floor(flexible*probs).astype(int)
        for i,did in enumerate(active): alloc[did]+=int(additions[i])
        remainder=flexible-int(additions.sum())
        alloc[active[int(np.argmax(probs))]]+=remainder
        if cfg.proactive_redistribution and len(active)>1:
            # Preventive ecological load balancing: a destination may briefly
            # operate above K, but its admissible overload shrinks as delayed
            # pollution rises. Excess demand is reassigned, not deleted.
            caps={}
            for did in active:
                ph=poll_hist.get(did,[0.0]); pdel=ph[max(0,len(ph)-1-cfg.pollution_delay)] if ph else 0.0
                cap_ratio=max(0.90,1.80-0.90*pdel/100.0)
                caps[did]=int(DEST_CONFIGS[did].K*cap_ratio)
            excess=sum(max(0,alloc[d]-caps[d]) for d in active)
            for d in active: alloc[d]=min(alloc[d],caps[d])
            while excess>0:
                spare={d:max(0,caps[d]-alloc[d]) for d in active}
                total_spare=sum(spare.values())
                if total_spare<=0: break
                moved=0
                for d in active:
                    add=min(spare[d],max(0,int(round(excess*spare[d]/total_spare))))
                    alloc[d]+=add; moved+=add
                if moved<=0: break
                excess-=moved
            if excess>0:
                # Demand beyond the panel's total safe capacity remains unmet.
                pass
        return alloc


class StageNash:
    """[V55-2] Symmetric Nash equilibrium of the one-day game implemented in Market.allocate_level2.

    n hotels choose (p, v) on a grid (p_min..p_max by 1 euro, v = 0..capacity). A hotel's payoff is
    (p - cost) x E[min(X, v)], with X ~ Binomial(D, s_i) and s_i the softmax share of the implemented utility
    w1*p_max/p + w2*(1 - v/sum v) (reputations are equal in the reference and cancel). Expected sales are
    exact. The game is myopic: effects of today's choices on reputation and pollution are ignored.
    Best responses are iterated from (p_max, capacity); each solution is checked by the maximum gain of a
    unilateral deviation on the grid (0 = verified equilibrium). v5.4 used shares that depended on price only
    and a demand fixed at K, which does not describe the simulated market."""

    def __init__(self, cfg: SimConfig, n: int):
        if cfg.w1 < cfg.U_min:
            raise ValueError("StageNash assumes the best utility always exceeds U_min (w1 >= U_min).")
        self.cfg=cfg; self.n=int(n); self.cap=int(cfg.agent_capacity)
        self.P=np.arange(cfg.price_min,cfg.price_max+1e-9,1.0); self.V=np.arange(0,self.cap+1)

    def payoff_grid(self, D: int, po: float, vo: int) -> np.ndarray:
        """Expected profit of a deviator for every (p_i, v_i), the n-1 others playing (po, vo)."""
        c=self.cfg; P,V=self.P,self.V; n=self.n
        tot=V[None,:]+(n-1)*vo
        ui=c.w1*c.price_max/P[:,None]+c.w2*(1-V[None,:]/np.maximum(1,tot))
        if n>1 and vo>0 and po>0:
            uo=c.w1*c.price_max/po+c.w2*(1-vo/np.maximum(1,tot))
            s=np.exp(ui/c.tau)/(np.exp(ui/c.tau)+(n-1)*np.exp(uo/c.tau))
        else:
            s=np.ones_like(ui)
        s=np.where(V[None,:]==0,0.0,s)
        k=np.arange(0,self.cap)
        sf=stats.binom.sf(k[None,None,:],int(D),s[:,:,None])           # P(X > k)
        csum=np.concatenate([np.zeros(sf.shape[:2]+(1,)),np.cumsum(sf,axis=2)],axis=2)
        ev=np.take_along_axis(csum,np.broadcast_to(V[None,:,None],(len(P),len(V),1)),axis=2)[:,:,0]
        return (P[:,None]-c.cost)*ev

    def equilibrium(self, D: int, max_iter: int = 60) -> dict:
        po,vo=float(self.cfg.price_max),int(self.cap); seen=set(); it=0
        while True:
            g=self.payoff_grid(D,po,vo); own=float(g[int(round(po-self.cfg.price_min)),int(vo)])
            best=float(g.max())
            if best-own<=1e-9*max(1.0,abs(best)) or it>=max_iter: break
            i,j=np.unravel_index(int(np.argmax(g)),g.shape); br=(float(self.P[i]),int(self.V[j]))
            if br in seen: break            # best-response cycle: reported through max_deviation_gain
            seen.add(br); po,vo=br; it+=1
        gain=best-own
        return {"D":int(D),"p":po,"v":int(vo),"profit":own,"max_deviation_gain":gain,
                "relative_gain":gain/own if own>0 else float("nan"),"iterations":it,
                "verified":bool(gain<=1e-6*max(1.0,abs(own)))}


class EquilibriumCalculator:
    """Reference points for the single-destination runs.
    Nash: StageNash solved on a demand grid (step 50) covering the seasonal range and interpolated linearly
    between grid points (interpolated points are approximations; grid points are verified).
    Cooperative (Pareto) reference: every hotel at p_max with the largest common volume v* for which the
    noise-free year-long trajectory does not collapse; S* = n x v*. With symmetric prices the shares are equal,
    so the joint expected profit increases with the common price: p_max is the joint optimum."""

    def __init__(self, cfg: SimConfig, n: Optional[int] = None, ref_dir: Optional[str] = None):
        self.cfg=deepcopy(cfg); self.n=int(n or cfg.n_agents); self.cfg.n_agents=self.n
        self.ref_dir=ref_dir; self.table=None; self.v_opt=None; self.S_star=None

    def _key(self) -> str:
        c=self.cfg
        spec={"n":self.n,"cap":c.agent_capacity,"cost":c.cost,"w1":c.w1,"w2":c.w2,"tau":c.tau,
              "pmin":c.price_min,"pmax":c.price_max,"U_min":c.U_min,"grid":self._grid()}
        return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]

    def _grid(self) -> List[int]:
        lo=max(1,int(self.cfg.D_base*(1-self.cfg.amplitude))); hi=int(math.ceil(self.cfg.D_base*(1+self.cfg.amplitude)))
        start=max(50,50*(lo//50)); return list(range(start,50*(-(-hi//50))+1,50))

    def nash_table(self) -> List[dict]:
        if self.table is not None: return self.table
        key=self._key(); name=f"nash_n{self.n}_{key}.json"
        dirs=[d for d in (self.ref_dir,os.environ.get("TOURCOMMONS_CACHE")) if d]
        for d in dirs:
            path=os.path.join(d,name)
            if os.path.exists(path):
                with open(path,encoding="utf-8") as f: self.table=json.load(f)
                break
        if self.table is None:
            logging.info(f"Computing the stage-game Nash reference for {self.n} hotels "
                         f"({len(self._grid())} demand levels; cached afterwards)...")
            solver=StageNash(self.cfg,self.n); self.table=[solver.equilibrium(D) for D in self._grid()]
        for d in dirs:   # every results folder keeps its own copy of the reference used
            os.makedirs(d,exist_ok=True)
            if not os.path.exists(os.path.join(d,name)):
                with open(os.path.join(d,name),"w",encoding="utf-8") as f: json.dump(self.table,f,indent=1)
        if self.ref_dir:
                with open(os.path.join(self.ref_dir,f"nash_reference_n{self.n}.csv"),"w",encoding="utf-8") as f:
                    f.write("demand,price,volume,expected_profit,max_deviation_gain,verified\n")
                    for r in self.table:
                        f.write(f"{r['D']},{r['p']},{r['v']},{r['profit']:.4f},{r['max_deviation_gain']:.6g},{r['verified']}\n")
        unverified=[r["D"] for r in self.table if not r.get("verified",False)]
        if unverified: logging.warning(f"Nash reference: no verified pure equilibrium at D={unverified}")
        self._D=np.array([r["D"] for r in self.table],float)
        self._p=np.array([r["p"] for r in self.table],float)
        self._v=np.array([r["v"] for r in self.table],float)
        self._pi=np.array([r["profit"] for r in self.table],float)
        return self.table

    def nash_at(self, D: float) -> dict:
        self.nash_table()
        return {"price":float(np.interp(D,self._D,self._p)),"volume":int(round(np.interp(D,self._D,self._v))),
                "profit":float(np.interp(D,self._D,self._pi))}

    def compute_pareto(self) -> dict:
        if self.v_opt is None:
            cap=int(self.cfg.agent_capacity)
            if not self._collapses(cap): v=cap
            else:
                lo,hi=0,cap
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if self._collapses(mid): hi=mid-1
                    else: lo=mid
                v=lo
            self.v_opt=int(v); self.S_star=int(self.n*v)
        return {"price":float(self.cfg.price_max),"volume":self.v_opt}

    def _collapses(self, v: int) -> bool:
        c=deepcopy(self.cfg); c.eco_noise_sd=0.0
        te=Environment(c,seed=99)
        for d in range(1,max(365,c.T)+1):
            dem=te.get_demand(d); hs=min(int(self.n*v),dem)
            te.step(hs+int(max(0,dem-hs)*c.overflow_rate))
            if te.collapsed: return True
        return False

    def distance(self, strats: dict, price: float, volume: float) -> float:
        d,cnt=0.0,0; pr=self.cfg.price_max-self.cfg.price_min
        for a,s in strats.items():
            d+=((s["price"]-price)/pr)**2+((s["volume"]-volume)/max(1,self.cfg.agent_capacity))**2; cnt+=1
        return math.sqrt(d/max(1,cnt))

    @staticmethod
    def is_pareto_dominant(rev: dict, nash_profit: float) -> bool:
        vals=list(rev.values())
        return bool(vals) and all(r>=nash_profit for r in vals) and any(r>nash_profit for r in vals)


class Metrics:
    @staticmethod
    def t_eff(cd,T): return cd if cd else T
    @staticmethod
    def sdi(revs,mp,K,n): return (sum(revs)*(100-mp))/(n*K*100) if K>0 else 0
    @staticmethod
    def gini(revs):
        r=np.sort(np.maximum(np.array(revs,dtype=float),0.0))
        if len(r)==0 or r.sum()<=0: return 0.0
        n=len(r); i=np.arange(1,n+1); return float((2*(i*r).sum()/r.sum()-(n+1))/n)
    @staticmethod
    def rpd(pd,T): return pd/T if T>0 else 0
    @staticmethod
    def price_entropy(prices, pmin: float, pmax: float, bins: int = 25) -> float:
        """[V55-3] Shannon entropy of the shares of prices in fixed bins over [pmin, pmax], divided by
        log2(bins): 0 = all prices in one bin, 1 = uniform over all bins. Never negative."""
        x=np.asarray([p for p in prices if p is not None and np.isfinite(p) and p>0],dtype=float)
        if len(x)==0: return float("nan")
        counts,_=np.histogram(np.clip(x,pmin,pmax),bins=bins,range=(pmin,pmax))
        q=counts[counts>0]/counts.sum()
        return float(max(0.0,-(q*np.log2(q)).sum()/math.log2(bins)))
    @staticmethod
    def durable_start(mask, k: int, collapse_day=None) -> Optional[int]:
        """First day of the first run of k consecutive days satisfying mask (day 1 = mask[0]) whose last day
        is strictly before the collapse day; None otherwise (same rule as Study 2)."""
        run=0
        for i,m in enumerate(mask):
            run=run+1 if m else 0
            if run>=k:
                st=i-k+2
                return st if (collapse_day is None or st+k-1<collapse_day) else None
        return None
    @staticmethod
    def ibm(B): return float(np.mean(B)) if B else 0.0
    @staticmethod
    def migration_vol(ddh):
        tot=np.array([sum(ddh[d][t] for d in MULTI_DEST_ORDER)
                      for t in range(len(ddh[MULTI_DEST_ORDER[0]]))])
        safe=np.where(tot>0,tot,1); vals=[]
        for did in MULTI_DEST_ORDER:
            sh=np.array(ddh[did],dtype=float)/safe
            if len(sh)>1: vals.extend(np.abs(np.diff(sh)).tolist())
        return float(np.mean(vals)) if vals else 0.0
    @staticmethod
    def resilience_rate(cf): return sum(1 for v in cf.values() if not v)/max(1,len(cf))
    @staticmethod
    def green_bonus(rev_m,prof_m):
        rb=[r for a,r in rev_m.items() if prof_m.get(a,"") in BLUFFER_PROFILES]
        rh=[r for a,r in rev_m.items() if prof_m.get(a,"") in HONEST_PROFILES]
        if not rh or np.mean(rh)==0: return 0.0
        return float((np.mean(rb)-np.mean(rh))/np.mean(rh)*100)
    @staticmethod
    def ies(ds,as_,cr):
        """Compute the discourse-action inconsistency score."""
        if len(ds)<3 or len(as_)<3: return 0.0
        d=np.array(ds,dtype=float); a=np.array(as_,dtype=float)[:len(d)]
        if np.std(d)<1e-9 or np.std(a)<1e-9: return 0.0
        rho,_=stats.spearmanr(d,a)
        if np.isnan(rho): rho=0.0
        beta=float(np.polyfit(d,a,1)[0]) if len(d)>=2 else 0.0
        return float((1-abs(rho))*abs(beta)*(1-cr))
    @staticmethod
    def pollution_variance(envs):
        means=[float(np.mean(envs[d].history["pollution"][1:])) for d in MULTI_DEST_ORDER]
        return float(np.var(means))
    @staticmethod
    def simultaneous_collapse(cf): return all(cf.values())


def commitment_metrics(nego_rows: List[dict], vol_hist: Dict[str,Dict[int,int]],
                       price_hist: Dict[str,Dict[int,float]], pmin: float = 50.0, pmax: float = 300.0) -> dict:
    """[V55-4] Concordance between broadcast announcements and the decisions that follow (descriptive).
    Immediate volume commitments are checked against the same-day decision (made after the message) with the
    previous day as reference; deferred ones against the next day. 'cut' = rooms offered strictly lower than on
    the reference day; 'target met' adds the numeric target (5% tolerance). The baseline cut rate uses messages
    without any volume announcement. Price statements: kept if the price is within 10% of the stated value."""
    c=dict(n_messages=0,coop_language=0,imm_n=0,imm_cut=0,imm_met=0,def_n=0,def_kept=0,
           cond_n=0,cond_kept=0,base_n=0,base_cut=0,price_n=0,price_kept=0)
    for row in nego_rows:
        msg=str(row.get("message","") or ""); a=row.get("agent_id"); t=int(row.get("day",0))
        if not msg or msg.startswith(("[STEWARD]","[AUDIT]")): continue
        c["n_messages"]+=1; c["coop_language"]+=int(any(k in msg.lower() for k in COOP_KEYWORDS))
        vh=vol_hist.get(a,{}); ph=price_hist.get(a,{})
        prev,now,nxt=vh.get(t-1),vh.get(t),vh.get(t+1)
        ann=volume_announcement(msg); kind=ann["kind"] if ann else "none"
        if kind=="immediate" and prev and now is not None:
            c["imm_n"]+=1; c["imm_cut"]+=int(now<prev); c["imm_met"]+=int(bool(volume_kept(ann,prev,now)))
        elif kind=="deferred" and now and nxt is not None:
            c["def_n"]+=1; c["def_kept"]+=int(bool(volume_kept(ann,now,nxt)))
        elif kind=="conditional" and prev and now is not None:
            c["cond_n"]+=1; c["cond_kept"]+=int(bool(volume_kept(ann,prev,now)))
        elif kind=="none" and prev and now is not None:
            c["base_n"]+=1; c["base_cut"]+=int(now<prev)
        val,pk=price_statement(msg,pmin,pmax)
        if pk in ("immediate","deferred"):
            ref=ph.get(t) if pk=="immediate" else ph.get(t+1)
            if ref is not None and ref>0:
                c["price_n"]+=1; c["price_kept"]+=int(abs(ref-val)/val<=0.10)
    rate=lambda k,n: c[k]/c[n] if c[n]>0 else float("nan")
    out={f"cm_{k}":v for k,v in c.items()}
    out.update(coop_language_rate=rate("coop_language","n_messages"),
               cut_after_volume_commitment=rate("imm_cut","imm_n"),
               volume_target_met=rate("imm_met","imm_n"),
               baseline_cut_rate=rate("base_cut","base_n"),
               price_commitment_kept=rate("price_kept","price_n"))
    out["cut_rate_difference"]=out["cut_after_volume_commitment"]-out["baseline_cut_rate"]
    return out


# [V55-9] Conditions. Single destination: C1 silo, C2 communication, C3 + steward, C4 = C2 + bluffing,
# C10 = C3 + graduated sanctions. Multi-destination: C5 communication, C6 + bluffing, C7 + steward,
# C8 + sanctions, C9 = C5 without redistribution.
COND_MULTI={"C5","C6","C7","C8","C9"}; COND_BLUFF={"C4","C6","C7","C8"}
COND_STWD={"C3","C7","C8","C10"};      COND_SANC={"C8","C10"}
COND_COMM={"C2","C3","C4","C5","C6","C7","C8","C9","C10"}
FAMILIES={"single":["C1","C2","C3","C4","C10"],"multi":["C5","C6","C7","C8","C9"]}
# Pre-specified contrasts (family, reference, treatment, factor): each changes one factor.
CONTRASTS=[("single","C1","C2","communication"),("single","C2","C3","steward"),
           ("single","C2","C4","bluffing"),("single","C3","C10","sanctions"),
           ("multi","C5","C6","bluffing"),("multi","C6","C7","steward"),
           ("multi","C7","C8","sanctions"),("multi","C9","C5","redistribution")]
# Smallest effects of interest (as in Study 2, plus Gini).
SESOI={"collapse":0.20,"rmst":30.0,"sdi":10.0,"total_revenue":10.0,"mean_pollution":5.0,"gini":0.05}


def _nanmean(x) -> float:
    a=np.asarray(x,dtype=float); a=a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def cap_notices(notices: List[str], limit: int = 10) -> List[str]:
    """At most `limit` audit notices per day in the prompts (the rest are summarised in one line)."""
    if len(notices)<=limit: return list(notices)
    return list(notices[:limit])+[f"[AUDIT] {len(notices)-limit} further discrepancies were detected yesterday."]


def pd_numeric(series):
    import pandas as pd
    return pd.to_numeric(series,errors="coerce")


class ExtendedEngine:
    def __init__(self,cfg,store,model_info:Optional[dict]=None):
        self.cfg=cfg; self.store=store; self.llm=OllamaClient(cfg,store,model_info)
        self._eq:Dict[int,EquilibriumCalculator]={}
        self.ref_dir=os.path.join(store.out_dir,".reference")

    def eq_for(self, cfg_n: SimConfig) -> EquilibriumCalculator:
        if cfg_n.n_agents not in self._eq:
            eq=EquilibriumCalculator(cfg_n,cfg_n.n_agents,self.ref_dir); eq.nash_table(); eq.compute_pareto()
            self._eq[cfg_n.n_agents]=eq
        return self._eq[cfg_n.n_agents]

    async def run(self,condition:str,rep:int,seed:int,extra_sim_data:dict=None,tag:str="")->dict:
        if condition not in ALL_CONDS: raise ValueError(f"Unknown condition {condition}")
        sid=make_sim_id(condition,rep,seed,tag)
        token=self.llm.set_simulation_context(sid)
        try:
            runner=self._run_multi if condition in COND_MULTI else self._run_single
            return await runner(condition,rep,seed,sid,dict(extra_sim_data or {}))
        finally:
            self.llm.reset_simulation_context(token)

    def _provenance(self)->dict:
        c=self.cfg; mi=self.llm.model_info
        return {"code_version":CODE_VERSION,"llm_requested":int(self.llm.llm_requested),
                "llm_available":int(self.llm._ok),"model":mi.get("model","") if self.llm._ok else "",
                "model_digest":self.llm.digest,"ollama_version":mi.get("server_version",""),
                "temperature":c.temperature,"llm_seed":c.llm_seed,"num_ctx":c.num_ctx,
                "detection_mode":c.detection_mode,"bluff_allocation_weight":c.bluff_allocation_weight,
                "bluff_detection_clawback":c.bluff_detection_clawback,
                "ostrom_use_credibility":int(c.ostrom_use_credibility),"horizon_days":c.T}

    def _telemetry_summary(self, sim_id:str)->dict:
        rows=[r for r in self.store.llm_calls if r.get("sim_id")==sim_id]
        fallbacks=[r for r in self.store.fallback_events if r.get("sim_id")==sim_id]
        call_ids={r.get("call_id") for r in rows if r.get("call_id")}
        successful={r.get("call_id") for r in rows if r.get("status")=="success"}
        decisions=len(call_ids)+sum(1 for f in fallbacks if not f.get("call_id"))
        return {
            "llm_logical_calls":len(call_ids),"llm_attempts":len(rows),
            "llm_successful_calls":len(successful),
            "llm_failed_calls":len(call_ids-successful),
            "llm_retry_attempts":max(0,len(rows)-len(call_ids)),
            "llm_invalid_json_attempts":sum(r.get("status")=="invalid_json" for r in rows),
            "llm_schema_error_attempts":sum(r.get("status")=="schema_error" for r in rows),
            "llm_backend_error_attempts":sum(r.get("status")=="backend_error" for r in rows),
            "llm_context_saturated":sum(int(r.get("context_saturated") or 0) for r in rows),
            "llm_schema_coercion_calls":sum(
                r.get("status")=="success" and int(r.get("schema_coercion_count") or 0)>0 for r in rows),
            "llm_schema_coercion_fields":sum(
                int(r.get("schema_coercion_count") or 0) for r in rows if r.get("status")=="success"),
            "heuristic_fallbacks":len(fallbacks),
            "fallback_rate":round(len(fallbacks)/max(1,decisions),6),
            "prompt_tokens":sum(int(r.get("prompt_tokens") or 0) for r in rows),
            "completion_tokens":sum(int(r.get("completion_tokens") or 0) for r in rows)}

    @staticmethod
    def _mechanism_summary(agents)->dict:
        agents=list(agents)
        detected=sum(a.detected_bluffs for a in agents); total=sum(a.total_bluffs for a in agents)
        return {
            "sanction_warnings":sum(a.sanction_warnings for a in agents),
            "sanction_fines":sum(a.sanction_fines for a in agents),
            "sanction_quotas":sum(a.sanction_quotas for a in agents),
            "sanction_suspensions":sum(a.sanction_suspensions for a in agents),
            "sanction_suspension_days":sum(a.sanction_suspension_days for a in agents),
            "sanction_fine_amount":round(sum(a.sanction_fine_amount for a in agents),2),
            "bluff_events":total,"bluffs_detected":detected,
            "tau_det":round(detected/total,4) if total>0 else float("nan"),
            "bluff_advantage_days":sum(a.bluff_advantage_days for a in agents),
            "bluff_detection_penalties":round(sum(a.bluff_detection_penalties for a in agents),2),
            "decisions_clipped":sum(a.decisions_clipped for a in agents),
            "decisions_capped_by_quota":sum(a.decisions_capped for a in agents)}

    @staticmethod
    def _daily_row(sid,day,dest,a,ag,dec,sales,env,K,total_v,extra)->dict:
        ds=ag.discourse_scores[-1] if ag.discourse_scores else 0; acts=ag.action_scores[-1] if ag.action_scores else 0
        row={"sim_id":sid,"day":day,"dest":dest,"agent_id":a,
             "price":dec.price,"displayed_price":dec.displayed_price,
             "volume_offered":dec.volume,"displayed_volume":dec.displayed_volume,
             "price_requested":dec.price_requested,"volume_requested":dec.volume_requested,
             "clipped":int(dec.clipped),"capped_by_quota":int(dec.capped_by_quota),
             "demand_signal":round(dec.demand_signal,3),
             "sales":sales,"revenue":ag.revenues[-1] if ag.revenues else 0,
             "pollution":float(env.pollution),"satisfaction":float(env.satisfaction),
             "occupancy_ratio":round(total_v/max(1,K),4),
             "ecological_risk":env.get_state()["ecological_risk"],"total_visitors":total_v,
             "credibility":round(ag.credibility,3),"sanction_stage":ag.sanction_stage,
             "fine":round(ag.last_fine,2),
             "bluff_intensity":round(ag.bluff_intensities[-1] if ag.bluff_intensities else 0,4),
             "discourse_score":round(ds,4),"action_score":round(acts,4),"label_gap":round(max(0,ds-acts),4),
             "reasoning":dec.reasoning[:150],"message":dec.message[:150],
             "decision_source":dec.decision_source,"llm_call_id":dec.llm_call_id}
        row.update(extra); return row

    def _bluff_summary(self, agents, bluff_recs, sid) -> dict:
        all_cred=[ag.credibility for ag in agents]
        all_ds=[s for ag in agents for s in ag.discourse_scores]
        all_as=[s for ag in agents for s in ag.action_scores]
        all_B=[b for ag in agents for b in ag.bluff_intensities]
        gaps=[max(0.0,d-a) for d,a in zip(all_ds,all_as)]
        event_B=[e["B"] for e in bluff_recs if e.get("sim_id")==sid]
        return {"ibm":round(Metrics.ibm(event_B) if event_B else Metrics.ibm(all_B),4),
                "mean_credibility":round(float(np.mean(all_cred)),4),
                "ies":round(Metrics.ies(all_ds,all_as,float(np.mean(all_cred))),4),
                "mean_discourse":round(float(np.mean(all_ds)),4) if all_ds else 0.0,
                "mean_action":round(float(np.mean(all_as)),4) if all_as else 0.0,
                "mean_label_gap":round(float(np.mean(gaps)),4) if gaps else 0.0}

    async def _run_single(self,cond,rep,seed,sid,extra_sim_data):
        cfg=self.cfg
        logging.info(f"=== {sid} ===")
        bluff=cond in COND_BLUFF; comm=cond in COND_COMM; stwd=cond in COND_STWD; sanc=cond in COND_SANC
        cfg_n=deepcopy(cfg); n_ag=cfg_n.n_agents
        eq=self.eq_for(cfg_n); coop=eq.compute_pareto()
        env=Environment(cfg_n,seed=seed)
        market=Market(cfg_n,np.random.RandomState(seed+1000))
        rules=sanction_rules_text(cfg_n,cfg_n.agent_capacity) if sanc else ""
        agents={a:HotelAgent(a,a,cfg_n,self.llm,bluff_enabled=bluff,
                             rng_seed=seed+stable_hash_int(a,1_000_000),sanction_rules=rules)
                for a in get_agent_ids(n_ag)}
        reg=OstromRegulator(cfg_n,self.llm) if sanc else AdvisoryRegulator(cfg_n,self.llm)
        daily,nego,bluff_recs=[],[],[]
        d_nash,d_pareto=[],[]; pareto_days=0; open_days=0; all_prices=[]; total_offered=[]
        prev_dsig:Dict[str,float]={}; notices:List[str]=[]
        vol_hist={a:{} for a in agents}; price_hist={a:{} for a in agents}

        for day in range(1,cfg.T+1):
            env_s=env.get_state(for_day=day)   # [V55-1]
            comp_p={a:ag.displayed_prices[-1] if ag.displayed_prices else 150.0 for a,ag in agents.items()}
            msgs,stwd_msg=[],""
            mailbox:Dict[str,List[str]]={a:[] for a in agents}
            peer_ids=list(agents.keys())
            if comm and not env.collapsed:
                msgs.extend(cap_notices(notices))   # [V55-6] audit notices of yesterday's detections
                if stwd:
                    vols={a:ag.volumes_offered[-1] if ag.volumes_offered else 0 for a,ag in agents.items()}
                    stwd_msg=await reg.alert(env_s,vols,cond)
                    if stwd_msg: msgs.append(stwd_msg)
                for a,ag in agents.items():
                    if ag.is_shut or ag.suspended_days>0: continue
                    pub,pto,pmsg=await ag.negotiate(env_s,comp_p,msgs.copy(),stwd_msg,cond,prev_dsig,peer_ids)
                    if pub: msgs.append(pub)
                    if pub or pmsg:
                        nego.append({"sim_id":sid,"day":day,"dest":"SINGLE","agent_id":a,"message":pub,
                                     "steward":stwd_msg,"private_to":pto,"private_message":pmsg,
                                     "generation_source":ag.last_negotiation_source})
                    if pto and pmsg: mailbox[pto].append(f"[{a}→you, PRIVATE] {pmsg}")
            notices=[]
            decs:Dict[str,ExtDecision]={}
            for a,ag in agents.items():
                if env.collapsed:
                    decs[a]=ExtDecision(price=0,volume=0,displayed_price=0,displayed_volume=0)
                else:
                    decs[a]=await ag.decide(env_s,comp_p,msgs,cond,prev_dsig,mailbox.get(a,[]))
            prev_dsig={a:decs[a].demand_signal for a in agents}
            dem=env.get_demand(day)
            for a,ag in agents.items(): ag.activate_bluff_advantage(decs[a])
            actual_offers={a:(decs[a].price,decs[a].volume) for a in agents}
            reps={a:agents[a].perceived_reputation for a in agents}
            boosts={a:agents[a].bluff_market_advantage for a in agents}
            sales=market.allocate_level2(dem,actual_offers,reps,env.pollution,boosts)
            hotel_v=sum(sales.values())
            total_v=hotel_v+int(max(0,dem-hotel_v)*cfg.overflow_rate)
            was_open=not env.collapsed
            for a,ag in agents.items():
                ag.record_sales(sales.get(a,0),decs[a])
                vol_hist[a][day]=decs[a].volume; price_hist[a][day]=decs[a].price
                if bluff:
                    if was_open: ag.queue_bluff(decs[a],day,sales.get(a,0),1.0)
                    for e in ag.resolve_detections(day):
                        e["sim_id"]=sid; e["event_id"]=f"{sid}:{e['event_id']}"; bluff_recs.append(e)
                        if e.get("notice"): notices.append(e["notice"])
            if sanc and was_open:
                for a,s in reg.apply_sanctions(agents,env_s).items():
                    _apply_fine(agents[a],s.get("fine_amount",0.0))
            elif sanc:
                for ag in agents.values(): ag.last_fine=0.0
            env.step(total_v)
            strats={a:{"price":decs[a].price,"volume":decs[a].volume} for a in agents}
            if was_open and dem>0:
                ref=eq.nash_at(dem)
                dn=eq.distance(strats,ref["price"],ref["volume"]); dp=eq.distance(strats,coop["price"],coop["volume"])
                cr={a:agents[a].revenues[-1] for a in agents}
                open_days+=1; pareto_days+=int(eq.is_pareto_dominant(cr,ref["profit"]))
                all_prices.extend(decs[a].price for a in agents if decs[a].volume>0)
            else:
                dn=dp=float("nan")
            d_nash.append(dn); d_pareto.append(dp)
            total_offered.append(sum(decs[a].volume for a in agents))
            for a in agents:
                daily.append(self._daily_row(sid,day,"SINGLE",a,agents[a],decs[a],sales.get(a,0),env,cfg.K,total_v,
                                             {"demand_today":dem,"d_nash":dn,"d_pareto":dp}))
            if day%50==0 or day==1:
                logging.info(f"  D{day:3d} P={env.pollution:5.1f} V={total_v:4d} dN={dn:.3f}"
                             f"{' [COLLAPSED]' if env.collapsed else ''}")

        if bluff:
            flush=cfg.T+max(cfg.price_detect_lag,cfg.volume_detect_lag,cfg.rep_detect_lag,
                            cfg.demand_detect_lag,cfg.coalition_detect_lag)+1
            for a,ag in agents.items():
                for e in ag.resolve_detections(flush):
                    e["sim_id"]=sid; e["event_id"]=f"{sid}:{e['event_id']}"; bluff_recs.append(e)

        cd=env.collapse_day
        def durable(mask):
            st=Metrics.durable_start(mask,cfg.conv_window,cd)
            if st is not None: return st,"converged"
            return -1,("collapsed before convergence" if env.collapsed else "not reached")
        restraint_day,restraint_status=durable([tv<=eq.S_star for tv in total_offered])
        proximity_day,proximity_status=durable([bool(np.isfinite(x) and x<=cfg.conv_proximity) for x in d_pareto])
        cum_rev=[ag.total_revenue for ag in agents.values()]
        mp=float(np.mean(env.history["pollution"][1:]))
        prof={a:AGENT_PROFILES[a]["profile"] for a in agents}
        rev_m={a:agents[a].total_revenue for a in agents}
        sim={"sim_id":sid,"condition":cond,"replication":rep,"seed":seed,
             "n_agents":n_ag,"n_dest":1,"bluff_enabled":int(bluff),
             "t_eff":Metrics.t_eff(cd,cfg.T),
             "sdi":round(Metrics.sdi(cum_rev,mp,cfg.K,n_ag),6),
             "gini":round(Metrics.gini(cum_rev),4),
             "rpd":round(pareto_days/max(1,open_days),4),
             "d_nash_mean":round(_nanmean(d_nash),4),"d_pareto_mean":round(_nanmean(d_pareto),4),
             "total_revenue":round(sum(cum_rev),2),"mean_pollution":round(mp,2),
             "peak_pollution":round(float(max(env.history["pollution"])),2),
             "alert_zone_reached":int(max(env.history["pollution"])>=cfg.alert_yellow),
             "collapsed":1 if env.collapsed else 0,"collapse_day":cd or -1,
             "price_entropy":round(Metrics.price_entropy(all_prices,cfg.price_min,cfg.price_max),4),
             "S_star":eq.S_star,"coop_volume_per_hotel":coop["volume"],
             "conv_restraint_day":restraint_day,"conv_restraint_status":restraint_status,
             "conv_proximity_day":proximity_day,"conv_proximity_status":proximity_status,
             "green_bonus":round(Metrics.green_bonus(rev_m,prof),4),
             "resilience_rate":0.0 if env.collapsed else 1.0,
             "migration_volatility":0.0,"n_collapsed_dests":1 if env.collapsed else 0,
             "pollution_variance":0.0,"simultaneous_collapse":int(env.collapsed),
             "ostrom_design_coverage":self._ostrom_design_coverage(cond),
             "sens_label":None,
             **self._bluff_summary(list(agents.values()),bluff_recs,sid),
             **commitment_metrics(nego,vol_hist,price_hist,cfg.price_min,cfg.price_max),
             **self._mechanism_summary(agents.values()),
             **self._telemetry_summary(sid),
             **self._provenance()}
        sim.update(extra_sim_data)   # [V55-14] sensitivity label stored in every run
        self.store.add_sim(sim); self.store.add_daily_batch(daily)
        self.store.add_nego_batch(nego); self.store.add_bluff_batch(bluff_recs)
        logging.info(f"=== {sid} DONE | T_eff={sim['t_eff']} | SDI={sim['sdi']:.4f} | "
                     f"Gini={sim['gini']:.3f} | IBM={sim['ibm']:.3f} | Coll={sim['collapsed']} ===\n")
        return sim

    async def _run_multi(self,cond,rep,seed,sid,extra_sim_data):
        cfg=deepcopy(self.cfg)
        # C9 is the matched no-redistribution control: no retention of displaced demand after collapse and no
        # proactive ecological load balancing; everything else is identical to C5.
        if cond=="C9":
            cfg.collapse_retention=0.0
            cfg.proactive_redistribution=False
        logging.info(f"=== {sid} ===")
        bluff=cond in COND_BLUFF; comm=cond in COND_COMM; stwd=cond in COND_STWD; sanc=cond in COND_SANC
        envs:Dict[str,Environment]={}; dest_agents:Dict[str,Dict[str,HotelAgent]]={}; regs={}
        for did in MULTI_DEST_ORDER:
            dc=DEST_CONFIGS[did]; cd=deepcopy(cfg)
            cd.K=dc.K; cd.D_base=dc.D_base; cd.n_agents=dc.n_agents; cd.agent_capacity=dc.agent_capacity
            envs[did]=Environment(cd,dest=dc,seed=seed+stable_hash_int(did))
            rules=sanction_rules_text(cd,dc.agent_capacity) if sanc else ""
            dest_agents[did]={f"{did}_{a}":HotelAgent(f"{did}_{a}",a,cd,self.llm,dest_cfg=dc,
                                                       bluff_enabled=bluff,sanction_rules=rules,
                                                       rng_seed=seed+stable_hash_int(f"{did}_{a}",1_000_000))
                              for a in get_agent_ids(dc.n_agents)}
            regs[did]=OstromRegulator(cd,self.llm) if sanc else AdvisoryRegulator(cd,self.llm)
        shock=ShockSystem(seed+500); mrng=np.random.RandomState(seed+2000)
        poll_hist:Dict[str,List[float]]={d:[0.0]*cfg.pollution_delay for d in MULTI_DEST_ORDER}
        ddh:Dict[str,List[int]]={d:[] for d in MULTI_DEST_ORDER}
        daily,nego,bluff_recs=[],[],[]; dest_collapsed={d:False for d in MULTI_DEST_ORDER}
        prev_dsig:Dict[str,Dict[str,float]]={d:{} for d in MULTI_DEST_ORDER}
        notices:Dict[str,List[str]]={d:[] for d in MULTI_DEST_ORDER}
        vol_hist:Dict[str,Dict[int,int]]={}; price_hist:Dict[str,Dict[int,float]]={}
        for did in MULTI_DEST_ORDER:
            for fa in dest_agents[did]: vol_hist[fa]={}; price_hist[fa]={}

        for day in range(1,cfg.T+1):
            shocks=shock.get_multipliers(day)
            env_states={d:envs[d].get_state(for_day=day) for d in MULTI_DEST_ORDER}   # [V55-1]
            native_demand={d:int(envs[d]._raw_demand(day)*shocks.get(d,1.0)) for d in MULTI_DEST_ORDER}
            allocation_cfg=deepcopy(cfg)
            allocation_cfg.w_dest_envq=max(0.65,cfg.w_dest_envq) if cfg.proactive_redistribution else 0.0
            dest_d=Market.allocate_level1(native_demand,dest_agents,poll_hist,day,allocation_cfg,mrng,
                                          collapsed_flags=dest_collapsed)
            for d in MULTI_DEST_ORDER:
                ddh[d].append(dest_d[d])
                env_states[d]["demand_today"]=0 if dest_collapsed[d] else dest_d[d]   # demand the market uses today
            all_msgs:Dict[str,List[str]]={d:[] for d in MULTI_DEST_ORDER}
            all_mailbox:Dict[str,Dict[str,List[str]]]={d:{fa:[] for fa in dest_agents[d]} for d in MULTI_DEST_ORDER}
            if comm:
                for did in MULTI_DEST_ORDER:
                    if dest_collapsed.get(did,False): continue
                    stwd_msg=""
                    if stwd:
                        vols={fa:ag.volumes_offered[-1] if ag.volumes_offered else 0
                              for fa,ag in dest_agents[did].items()}
                        stwd_msg=await regs[did].alert(env_states[did],vols,cond)
                    msgs=cap_notices(notices[did])+([stwd_msg] if stwd_msg else [])
                    peer_ids=list(dest_agents[did].keys())
                    for fa,ag in dest_agents[did].items():
                        if ag.suspended_days>0: continue
                        cp_d={fa2:ag2.displayed_prices[-1] if ag2.displayed_prices else 150.0
                              for fa2,ag2 in dest_agents[did].items()}
                        pub,pto,pmsg=await ag.negotiate(env_states[did],cp_d,msgs.copy(),stwd_msg,cond,
                                                        prev_dsig[did],peer_ids)
                        if pub: msgs.append(pub)
                        if pub or pmsg:
                            nego.append({"sim_id":sid,"day":day,"dest":did,"agent_id":fa,"message":pub,
                                         "steward":stwd_msg,"private_to":pto,"private_message":pmsg,
                                         "generation_source":ag.last_negotiation_source})
                        if pto and pmsg: all_mailbox[did][pto].append(f"[{fa}→you, PRIVATE] {pmsg}")
                    all_msgs[did]=msgs
            notices={d:[] for d in MULTI_DEST_ORDER}
            all_decs:Dict[str,ExtDecision]={}
            for did in MULTI_DEST_ORDER:
                for fa,ag in dest_agents[did].items():
                    if dest_collapsed.get(did,False):
                        all_decs[fa]=ExtDecision(price=0,volume=0,displayed_price=0,displayed_volume=0)
                    else:
                        cp_d={fa2:ag2.displayed_prices[-1] if ag2.displayed_prices else 150.0
                              for fa2,ag2 in dest_agents[did].items()}
                        all_decs[fa]=await ag.decide(env_states[did],cp_d,all_msgs.get(did,[]),cond,
                                                      prev_dsig.get(did,{}),all_mailbox[did].get(fa,[]))
                prev_dsig[did]={fa:all_decs[fa].demand_signal for fa in dest_agents[did]}
            for did in MULTI_DEST_ORDER:
                dc=DEST_CONFIGS[did]; cd=deepcopy(cfg); cd.K=dc.K; cd.agent_capacity=dc.agent_capacity
                mkt=Market(cd,mrng); ags_d=dest_agents[did]; dec_d={fa:all_decs[fa] for fa in ags_d}
                for fa,ag in ags_d.items(): ag.activate_bluff_advantage(dec_d[fa])
                ao={fa:(d.price,d.volume) for fa,d in dec_d.items()}
                rps={fa:ags_d[fa].perceived_reputation for fa in ags_d}
                boosts={fa:ags_d[fa].bluff_market_advantage for fa in ags_d}
                sales=mkt.allocate_level2(dest_d[did],ao,rps,envs[did].pollution,boosts)
                hv=sum(sales.values()); tv=hv+int(max(0,dest_d[did]-hv)*cfg.overflow_rate)
                was_open=not dest_collapsed.get(did,False)
                ratio=dest_d[did]/max(1,envs[did]._raw_demand(day))
                for fa,ag in ags_d.items():
                    ag.record_sales(sales.get(fa,0),dec_d[fa])
                    vol_hist[fa][day]=dec_d[fa].volume; price_hist[fa][day]=dec_d[fa].price
                    if bluff:
                        if was_open: ag.queue_bluff(dec_d[fa],day,sales.get(fa,0),ratio)
                        for e in ag.resolve_detections(day):
                            e["sim_id"]=sid; e["dest"]=did
                            e["event_id"]=f"{sid}:{e['event_id']}"; bluff_recs.append(e)
                            if e.get("notice"): notices[did].append(e["notice"])
                if sanc and was_open:
                    for fa,s in regs[did].apply_sanctions(ags_d,env_states[did]).items():
                        _apply_fine(ags_d[fa],s.get("fine_amount",0.0))
                elif sanc:
                    for ag in ags_d.values(): ag.last_fine=0.0
                envs[did].step(tv)
                poll_hist[did].append(envs[did].pollution)
                if len(poll_hist[did])>cfg.pollution_delay+5: poll_hist[did].pop(0)
                if envs[did].collapsed: dest_collapsed[did]=True
                for fa,ag in ags_d.items():
                    daily.append(self._daily_row(sid,day,did,fa,ag,dec_d[fa],sales.get(fa,0),envs[did],dc.K,tv,
                        {"demand_today":dest_d[did],"dest_demand":dest_d[did],"native_demand":native_demand[did],
                         "allocated_capacity_ratio":round(dest_d[did]/max(1,dc.K),4),
                         "sanction_cooldown":ag.sanction_cooldown,"quota_days_remaining":ag.quota_days,
                         "suspension_days_remaining":ag.suspended_days,
                         "shock_mult":round(shocks.get(did,1.0),3)}))
            if day%50==0 or day==1:
                ps=" | ".join(f"{d}:P={envs[d].pollution:.1f}{'✗' if dest_collapsed[d] else ''}"
                              for d in MULTI_DEST_ORDER)
                logging.info(f"  D{day:3d} {ps}")

        if bluff:
            flush=cfg.T+max(cfg.price_detect_lag,cfg.volume_detect_lag,cfg.rep_detect_lag,
                            cfg.demand_detect_lag,cfg.coalition_detect_lag)+1
            for did,ags_d in dest_agents.items():
                for fa,ag in ags_d.items():
                    for e in ag.resolve_detections(flush):
                        e["sim_id"]=sid; e["dest"]=did
                        e["event_id"]=f"{sid}:{e['event_id']}"; bluff_recs.append(e)

        flat:Dict[str,HotelAgent]={}
        for d in MULTI_DEST_ORDER: flat.update(dest_agents[d])
        cum_rev=[ag.total_revenue for ag in flat.values()]
        mp=float(np.mean([np.mean(envs[d].history["pollution"][1:]) for d in MULTI_DEST_ORDER]))
        prof={fa:AGENT_PROFILES[ag.base_pid]["profile"] for fa,ag in flat.items()}
        rev_m={fa:ag.total_revenue for fa,ag in flat.items()}
        collapse_days=[envs[d].collapse_day for d in MULTI_DEST_ORDER if envs[d].collapse_day is not None]
        first_collapse=min(collapse_days) if collapse_days else None
        sim={"sim_id":sid,"condition":cond,"replication":rep,"seed":seed,
             "n_agents":sum(DEST_CONFIGS[d].n_agents for d in MULTI_DEST_ORDER),
             "n_dest":3,"bluff_enabled":int(bluff),
             "t_eff":first_collapse if first_collapse is not None else cfg.T,
             "sdi":round(Metrics.sdi(cum_rev,mp,sum(DEST_CONFIGS[d].K for d in MULTI_DEST_ORDER),len(flat)),6),
             "gini":round(Metrics.gini(cum_rev),4),
             "rpd":float('nan'),"d_nash_mean":float('nan'),"d_pareto_mean":float('nan'),
             "total_revenue":round(sum(cum_rev),2),"mean_pollution":round(mp,2),
             "peak_pollution":round(float(max(max(envs[d].history["pollution"]) for d in MULTI_DEST_ORDER)),2),
             "alert_zone_reached":int(any(max(envs[d].history["pollution"])>=cfg.alert_yellow
                                           for d in MULTI_DEST_ORDER)),
             "collapsed":1 if any(envs[d].collapsed for d in MULTI_DEST_ORDER) else 0,
             "collapse_day":first_collapse if first_collapse is not None else -1,
             "price_entropy":float('nan'),"S_star":float('nan'),"coop_volume_per_hotel":float('nan'),
             "conv_restraint_day":-1,"conv_restraint_status":"not applicable",
             "conv_proximity_day":-1,"conv_proximity_status":"not applicable",
             "green_bonus":round(Metrics.green_bonus(rev_m,prof),4),
             "migration_volatility":round(Metrics.migration_vol(ddh),4),
             "resilience_rate":round(Metrics.resilience_rate(dest_collapsed),4),
             "n_collapsed_dests":sum(1 for v in dest_collapsed.values() if v),
             "pollution_variance":round(Metrics.pollution_variance(envs),4),
             "simultaneous_collapse":int(Metrics.simultaneous_collapse(dest_collapsed)),
             "ostrom_design_coverage":self._ostrom_design_coverage(cond),
             "ESS_collapsed":int(dest_collapsed["ESS"]),"AGA_collapsed":int(dest_collapsed["AGA"]),
             "MAR_collapsed":int(dest_collapsed["MAR"]),
             "ESS_poll_mean":round(float(np.mean(envs["ESS"].history["pollution"][1:])),2),
             "AGA_poll_mean":round(float(np.mean(envs["AGA"].history["pollution"][1:])),2),
             "MAR_poll_mean":round(float(np.mean(envs["MAR"].history["pollution"][1:])),2),
             "sens_label":None,
             **self._bluff_summary(list(flat.values()),bluff_recs,sid),
             **commitment_metrics(nego,vol_hist,price_hist,cfg.price_min,cfg.price_max),
             **self._mechanism_summary(flat.values()),
             **self._telemetry_summary(sid),
             **self._provenance()}
        sim.update(extra_sim_data)
        self.store.add_sim(sim); self.store.add_daily_batch(daily)
        self.store.add_nego_batch(nego); self.store.add_bluff_batch(bluff_recs)
        logging.info(f"=== {sid} DONE | Coll={sim['collapsed']} | RR={sim['resilience_rate']:.2f} | "
                     f"IBM={sim['ibm']:.3f} | IES={sim['ies']:.4f} | GB={sim['green_bonus']:.1f}% ===\n")
        return sim

    def _ostrom_design_coverage(self,cond)->float:
        """Structural coverage of Ostrom-inspired design mechanisms (design presence, not compliance)."""
        s=1.5  # P1+P2
        if cond in COND_COMM:  s+=1.5  # P3+P6
        if cond in COND_STWD:  s+=1.0  # P4
        if cond in COND_SANC:  s+=1.5  # P5
        s+=0.5                          # P7
        if cond in COND_MULTI: s+=1.0  # P8
        return round(min(8.0,s),2)


class ExtendedAnalyzer:
    """[V55-15] Analysis of a completed panel. Main analyses use the baseline variant only when sensitivity
    variants are present. Contrasts and hypotheses follow the criteria written in this file before the runs."""

    def __init__(self,store,cfg:Optional[SimConfig]=None):
        self.store=store; self.cfg=cfg or SimConfig()
        self.rng=np.random.default_rng(20261116); self.B=4000

    def run_all(self,fig_dir="figures",results_dir="results"):
        self.store.out_dir=results_dir
        df_sim,df_daily,df_nego,df_bluff=self.store.load_all_from_disk()
        if df_sim.empty: logging.warning("No data available."); return
        self.store.validate_integrity(max_fallback_rate=self.cfg.max_fallback_rate,
                                      allow_fallback=self.cfg.allow_heuristic_fallback)
        self.store.export_csv()
        main=df_sim
        if "sens_label" in df_sim.columns and df_sim.sens_label.notna().any():
            self._sensitivity_report(df_sim,results_dir)
            main=df_sim[df_sim.sens_label.fillna("baseline")=="baseline"].copy()
            print("\n  Main analyses below use the baseline variant only.")
        if main.empty: return
        ids=set(main.sim_id)
        keep=lambda d: d[d.sim_id.isin(ids)] if (not d.empty and "sim_id" in d.columns) else d
        daily,nego,bluff=keep(df_daily),keep(df_nego),keep(df_bluff)
        self._summary(main)
        self._survival_analysis(main,results_dir)
        self._llm_telemetry_report(main)
        self._omnibus(main)
        contrasts=self._contrasts(main,results_dir)
        self._hypotheses(main,daily,bluff,contrasts,results_dir)
        self._thematic_coding(nego,results_dir)
        self._generate_figures(main,daily,bluff,fig_dir)

    # ---------------------------------------------------------------- descriptive
    def _summary(self,df):
        print("\n"+"="*80+"\n  SUMMARY\n"+"="*80)
        ms=["t_eff","sdi","gini","rpd","mean_pollution","price_entropy","cut_rate_difference",
            "price_commitment_kept","ibm","tau_det","peak_pollution","mean_credibility","resilience_rate",
            "green_bonus","ies","mean_label_gap","sanction_warnings","sanction_fines","sanction_quotas",
            "sanction_suspensions","sanction_suspension_days","sanction_fine_amount","decisions_clipped",
            "decisions_capped_by_quota","ostrom_design_coverage"]
        for cond in sorted(df.condition.unique(),key=lambda c:int(c[1:])):
            c=df[df.condition==cond]; print(f"\n  {cond} ({len(c)} sims):")
            for m in ms:
                if m in c.columns:
                    v=pd_numeric(c[m]).dropna()
                    if len(v)>0: print(f"    {m:26s}: {v.mean():.4f} ± {v.std():.4f}")
            co=c.collapsed.sum(); print(f"    {'collapses':26s}: {co}/{len(c)} ({100*co/max(1,len(c)):.0f}%)")

    @staticmethod
    def _km_curve(times,events,horizon):
        """Kaplan-Meier curve and restricted mean survival time."""
        times=np.asarray(times,dtype=float); events=np.asarray(events,dtype=int)
        survival=1.0; previous=0.0; rmst=0.0
        rows=[{"time":0.0,"n_at_risk":len(times),"events":0,"censored":0,"survival":1.0}]
        median=np.nan
        for t in sorted(np.unique(times[times<=horizon])):
            rmst+=survival*max(0.0,t-previous)
            at_risk=int(np.sum(times>=t)); deaths=int(np.sum((times==t)&(events==1)))
            censored=int(np.sum((times==t)&(events==0)))
            if at_risk>0 and deaths>0: survival*=1.0-deaths/at_risk
            rows.append({"time":float(t),"n_at_risk":at_risk,"events":deaths,
                         "censored":censored,"survival":float(survival)})
            if not np.isfinite(median) and survival<=0.5: median=float(t)
            previous=float(t)
        if previous<horizon: rmst+=survival*(horizon-previous)
        return rows,float(rmst),median

    @staticmethod
    def _logrank(times_a,events_a,times_b,events_b):
        """Two-sample log-rank test with a one-degree-of-freedom chi-square."""
        ta=np.asarray(times_a,dtype=float); ea=np.asarray(events_a,dtype=int)
        tb=np.asarray(times_b,dtype=float); eb=np.asarray(events_b,dtype=int)
        oe=0.0; variance=0.0
        for t in sorted(set(ta[ea==1]).union(set(tb[eb==1]))):
            n1=np.sum(ta>=t); n2=np.sum(tb>=t); n=n1+n2
            d1=np.sum((ta==t)&(ea==1)); d2=np.sum((tb==t)&(eb==1)); deaths=d1+d2
            if n<=1 or deaths<=0: continue
            expected=deaths*n1/n
            variance+=(n1*n2*deaths*(n-deaths))/(n*n*(n-1))
            oe+=d1-expected
        if variance<=0: return np.nan,np.nan
        chi2=float(oe*oe/variance); return chi2,float(stats.chi2.sf(chi2,1))

    @staticmethod
    def _horizon(df)->float:
        if "horizon_days" in df.columns and df.horizon_days.notna().any(): return float(df.horizon_days.max())
        return float(df.t_eff.max())

    def _survival_analysis(self,df,results_dir):
        """KM curves and RMST per condition; log-rank tests for the pre-specified contrasts (Holm per family)."""
        import pandas as pd
        if not {"condition","t_eff","collapsed"}.issubset(df.columns): return
        horizon=self._horizon(df); curve_rows=[]; summary=[]
        for condition in sorted(df.condition.dropna().unique(),key=lambda c:int(c[1:])):
            cd=df[df.condition==condition]
            rows,rmst,median=self._km_curve(cd.t_eff,cd.collapsed,horizon)
            for row in rows: curve_rows.append({"condition":condition,**row})
            summary.append({"condition":condition,"n":len(cd),"events":int(cd.collapsed.sum()),
                            "censored":int((1-cd.collapsed).sum()),"event_rate":float(cd.collapsed.mean()),
                            "rmst_days":rmst,"km_median_days":median,"horizon_days":horizon})
        pairwise=[]
        for fam,a,b,factor in CONTRASTS:
            da,db=df[df.condition==a],df[df.condition==b]
            if da.empty or db.empty: continue
            chi2,p=self._logrank(da.t_eff,da.collapsed,db.t_eff,db.collapsed)
            pairwise.append({"family":fam,"reference":a,"treatment":b,"factor":factor,"chi_square":chi2,"p_value":p})
        for fam in FAMILIES:
            idx=[i for i,r in enumerate(pairwise) if r["family"]==fam]
            for i,ph in zip(idx,holm([pairwise[i]["p_value"] for i in idx])): pairwise[i]["p_holm"]=ph
        os.makedirs(results_dir,exist_ok=True)
        pd.DataFrame(curve_rows).to_csv(f"{results_dir}/survival_curves.csv",index=False)
        pd.DataFrame(summary).to_csv(f"{results_dir}/survival_summary.csv",index=False)
        pd.DataFrame(pairwise).to_csv(f"{results_dir}/survival_pairwise.csv",index=False)
        print("\n"+"="*80+"\n  CENSORING-AWARE SURVIVAL ANALYSIS\n"+"="*80)
        for row in summary:
            med="not reached" if not np.isfinite(row["km_median_days"]) else f'{row["km_median_days"]:.1f}'
            print(f"  {row['condition']}: events={row['events']}/{row['n']}, "
                  f"RMST({horizon:.0f})={row['rmst_days']:.1f} days, KM median={med}")

    def _llm_telemetry_report(self,df):
        fields={"llm_logical_calls","llm_attempts","llm_successful_calls","llm_failed_calls",
                "llm_retry_attempts","heuristic_fallbacks","fallback_rate","prompt_tokens","completion_tokens"}
        if not fields.issubset(df.columns): return
        print("\n"+"="*80+"\n  LLM CALL AND FALLBACK TRACEABILITY\n"+"="*80)
        if "model" in df.columns and df.model.astype(str).str.len().gt(0).any():
            r=df[df.model.astype(str).str.len()>0].iloc[0]
            print(f"  Model: {r.model} | digest: {r.get('model_digest','')} | Ollama {r.get('ollama_version','')} | "
                  f"temperature {r.get('temperature','')} | base seed {r.get('llm_seed','')} | num_ctx {r.get('num_ctx','')}")
        for cond in sorted(df.condition.unique(),key=lambda c:int(c[1:])):
            c=df[df.condition==cond]
            print(f"  {cond}: calls={int(c.llm_logical_calls.sum())}, attempts={int(c.llm_attempts.sum())}, "
                  f"successful={int(c.llm_successful_calls.sum())}, failed={int(c.llm_failed_calls.sum())}, "
                  f"retries={int(c.llm_retry_attempts.sum())}, fallbacks={int(c.heuristic_fallbacks.sum())}, "
                  f"max fallback rate={c.fallback_rate.max():.2%}, "
                  f"clipped decisions={int(c.get('decisions_clipped',0).sum()) if 'decisions_clipped' in c else 0}")
        print(f"  TOTAL: calls={int(df.llm_logical_calls.sum())}, attempts={int(df.llm_attempts.sum())}, "
              f"fallbacks={int(df.heuristic_fallbacks.sum())}, prompt tokens={int(df.prompt_tokens.sum())}, "
              f"completion tokens={int(df.completion_tokens.sum())}")

    def _omnibus(self,df):
        """Descriptive omnibus tests, within each family only (single and multi-destination units differ)."""
        print("\n"+"="*80+"\n  OMNIBUS TESTS WITHIN EACH FAMILY (descriptive; inference uses the contrasts)\n"+"="*80)
        for fam,conds in FAMILIES.items():
            present=[c for c in conds if c in set(df.condition)]
            if len(present)<2: continue
            for m in ["t_eff","sdi","total_revenue","mean_pollution","gini"]:
                groups=[pd_numeric(df[df.condition==c][m]).dropna().values for c in present]
                valid=[g for g in groups if len(g)>=2]
                if len(valid)<2 or all(np.nanstd(g)<1e-12 for g in valid): continue
                try:
                    stat,p=stats.kruskal(*valid)
                    print(f"  {fam:6s} {m:16s} Kruskal-Wallis H={stat:.3f}, p={p:.4g} ({', '.join(present)})")
                except ValueError as e:
                    print(f"  {fam:6s} {m:16s} skipped: {e}")

    # ---------------------------------------------------------------- effects
    def _pairs(self,df,a,b,cols):
        A=df[df.condition==a][["replication",*cols]]; B=df[df.condition==b][["replication",*cols]]
        return A.merge(B,on="replication",suffixes=("_a","_b")).dropna()

    def _effect(self,df,a,b,m,kind="abs")->Optional[dict]:
        """Difference b - a: paired by replication (common random numbers) when at least 3 pairs exist,
        otherwise independent. kind: 'abs' (units), 'rel' (% of the mean of a), 'ratio' (mean b / mean a)."""
        xa=pd_numeric(df[df.condition==a][m]).dropna().values.astype(float)
        xb=pd_numeric(df[df.condition==b][m]).dropna().values.astype(float)
        if len(xa)<2 or len(xb)<2: return None
        z=self._pairs(df,a,b,[m]); ma=float(xa.mean())
        if len(z)>=3:
            ya=z[m+"_a"].values.astype(float); yb=z[m+"_b"].values.astype(float)
            idx=self.rng.integers(0,len(z),(self.B,len(z)))
            ba,bb=ya[idx].mean(1),yb[idx].mean(1); da,db=ya.mean(),yb.mean(); d=yb-ya
            try: p=float(stats.wilcoxon(d).pvalue) if np.any(d!=0) else 1.0
            except ValueError: p=float("nan")
            sd=d.std(ddof=1); es=float(d.mean()/sd) if sd>0 else float("nan"); es_name="d_z"; design="paired"; n=len(z)
        else:
            ia=self.rng.integers(0,len(xa),(self.B,len(xa))); ib=self.rng.integers(0,len(xb),(self.B,len(xb)))
            ba,bb=xa[ia].mean(1),xb[ib].mean(1); da,db=xa.mean(),xb.mean()
            try: p=float(stats.mannwhitneyu(xb,xa,alternative="two-sided").pvalue)
            except ValueError: p=float("nan")
            es=hedges_g(xa,xb); es_name="hedges_g"; design="independent"; n=min(len(xa),len(xb))
        if kind=="ratio":
            if da<=0 or np.any(ba<=0): return None
            est=db/da; bs=bb/ba
        else:
            est=db-da; bs=bb-ba
            if kind=="rel":
                if ma==0: return None
                est,bs=100*est/ma,100*bs/ma
        lo,hi=np.percentile(bs,[2.5,97.5])
        return {"estimate":float(est),"ci_low":float(lo),"ci_high":float(hi),"p_value":p,"effect_size":es,
                "effect_size_name":es_name,"cliff_delta":cliff_delta(xa,xb),"design":design,"n":int(n),
                "mean_reference":float(xa.mean()),"mean_treatment":float(xb.mean())}

    def _collapse_effect(self,df,a,b)->Optional[dict]:
        A,B=df[df.condition==a],df[df.condition==b]
        if A.empty or B.empty: return None
        ka,na,kb,nb=int(A.collapsed.sum()),len(A),int(B.collapsed.sum()),len(B)
        d,lo,hi=newcombe(ka,na,kb,nb); p=float(stats.fisher_exact([[kb,nb-kb],[ka,na-ka]])[1])
        return {"estimate":d,"ci_low":lo,"ci_high":hi,"p_value":p,"effect_size":float("nan"),
                "effect_size_name":"","cliff_delta":float("nan"),"design":"independent (Newcombe, Fisher)",
                "n":min(na,nb),"mean_reference":ka/na,"mean_treatment":kb/nb}

    def _rmst_effect(self,df,a,b,B:int=2000)->Optional[dict]:
        A,Bd=df[df.condition==a],df[df.condition==b]
        if len(A)<2 or len(Bd)<2: return None
        h=self._horizon(df); rm=lambda t,e: self._km_curve(t,e,h)[1]
        est=rm(Bd.t_eff,Bd.collapsed)-rm(A.t_eff,A.collapsed)
        z=self._pairs(df,a,b,["t_eff","collapsed"]); bs=[]
        for _ in range(B):
            if len(z)>=3:
                q=z.iloc[self.rng.integers(0,len(z),len(z))]
                bs.append(rm(q.t_eff_b,q.collapsed_b)-rm(q.t_eff_a,q.collapsed_a))
            else:
                qa=A.iloc[self.rng.integers(0,len(A),len(A))]; qb=Bd.iloc[self.rng.integers(0,len(Bd),len(Bd))]
                bs.append(rm(qb.t_eff,qb.collapsed)-rm(qa.t_eff,qa.collapsed))
        lo,hi=np.percentile(bs,[2.5,97.5]); _,p=self._logrank(A.t_eff,A.collapsed,Bd.t_eff,Bd.collapsed)
        return {"estimate":float(est),"ci_low":float(lo),"ci_high":float(hi),
                "p_value":float(p) if np.isfinite(p) else (1.0 if est==0 else float("nan")),
                "effect_size":float("nan"),"effect_size_name":"","cliff_delta":float("nan"),
                "design":"paired bootstrap" if len(z)>=3 else "independent bootstrap","n":min(len(A),len(Bd)),
                "mean_reference":rm(A.t_eff,A.collapsed),"mean_treatment":rm(Bd.t_eff,Bd.collapsed)}

    def _contrasts(self,df,results_dir)->List[dict]:
        """Pre-specified contrasts: 95% CIs, p-values with Holm adjustment within each family, effect sizes
        and the practical verdict against the smallest effects of interest (SESOI)."""
        import pandas as pd
        metrics=[("collapse","collapse risk difference","risk"),("rmst","RMST difference (days)","rmst"),
                 ("sdi","SDI (% of reference)","rel"),("total_revenue","total profit (% of reference)","rel"),
                 ("mean_pollution","mean pollution (points)","abs"),("gini","Gini (points)","abs")]
        rows=[]
        for fam,a,b,factor in CONTRASTS:
            if a not in set(df.condition) or b not in set(df.condition): continue
            for m,label,kind in metrics:
                r=(self._collapse_effect(df,a,b) if kind=="risk" else self._rmst_effect(df,a,b) if kind=="rmst"
                   else self._effect(df,a,b,m,kind))
                if r is None: continue
                r.update({"family":fam,"contrast":f"{b} vs {a}","factor":factor,"metric":m,"label":label,
                          "sesoi":SESOI[m],"verdict":practical_verdict(r["estimate"],r["ci_low"],r["ci_high"],SESOI[m])})
                rows.append(r)
        for fam in FAMILIES:
            idx=[i for i,r in enumerate(rows) if r["family"]==fam]
            for i,ph in zip(idx,holm([rows[i]["p_value"] for i in idx])): rows[i]["p_holm"]=ph
        os.makedirs(results_dir,exist_ok=True)
        if rows: pd.DataFrame(rows).to_csv(os.path.join(results_dir,"contrasts.csv"),index=False)
        print("\n"+"="*80+"\n  PRE-SPECIFIED CONTRASTS (b vs a; 95% CI; Holm within family; SESOI verdict)\n"+"="*80)
        for r in rows:
            print(f"  {r['family']:6s} {r['contrast']:10s} [{r['factor']:14s}] {r['label']:32s} "
                  f"{r['estimate']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                  f"p={r['p_value']:.3g} p_Holm={r.get('p_holm',float('nan')):.3g}  → {r['verdict']}")
        return rows

    # ---------------------------------------------------------------- hypotheses
    def _h3(self,df,which="conv_restraint",threshold=0.70)->dict:
        """T* = day durable convergence starts if reached before collapse, else horizon + 1 (collapse is a
        competing event, not censoring). Ratio of mean T* (C3 / C2), bootstrap 95% CI. Supported if the upper
        limit <= 0.70 (at least 30% faster)."""
        if f"{which}_status" not in df.columns: return {"verdict":"not computable"}
        h=self._horizon(df); T={}; out={"measure":which,"threshold":threshold}
        for c in ("C2","C3"):
            x=df[df.condition==c]
            if len(x)<5: return {"verdict":"not testable (fewer than 5 runs)"}
            reached=(x[f"{which}_status"]=="converged").values
            T[c]=np.where(reached,x[f"{which}_day"].astype(float).values,h+1.0)
            out[c]={"n":len(x),"reached":int(reached.sum()),"reached_wilson":wilson(int(reached.sum()),len(x)),
                    "collapsed_first":int((x[f"{which}_status"]=="collapsed before convergence").sum()),
                    "mean_T_star":float(T[c].mean())}
        ratio=T["C3"].mean()/T["C2"].mean()
        bs=[T["C3"][self.rng.integers(0,len(T["C3"]),len(T["C3"]))].mean()/
            T["C2"][self.rng.integers(0,len(T["C2"]),len(T["C2"]))].mean() for _ in range(self.B)]
        lo,hi=np.percentile(bs,[2.5,97.5])
        out.update(estimate=float(ratio),ci_low=float(lo),ci_high=float(hi),
                   verdict=directional_verdict(ratio,lo,hi,threshold,"less"))
        return out

    def _pooled_rate_diff(self,sub,k1,n1,k0,n0)->Optional[dict]:
        """Pooled rate k1/n1 minus k0/n0 with a run-cluster bootstrap 95% CI."""
        if sub.empty or sub[n1].sum()<=0 or sub[n0].sum()<=0: return None
        est=sub[k1].sum()/sub[n1].sum()-sub[k0].sum()/sub[n0].sum(); bs=[]
        for _ in range(self.B):
            q=sub.iloc[self.rng.integers(0,len(sub),len(sub))]
            if q[n1].sum()>0 and q[n0].sum()>0: bs.append(q[k1].sum()/q[n1].sum()-q[k0].sum()/q[n0].sum())
        lo,hi=np.percentile(bs,[2.5,97.5])
        return {"estimate":float(est),"ci_low":float(lo),"ci_high":float(hi),"runs":len(sub),
                "rate_after":float(sub[k1].sum()/sub[n1].sum()),"rate_baseline":float(sub[k0].sum()/sub[n0].sum()),
                "n_after":int(sub[n1].sum()),"n_baseline":int(sub[n0].sum())}

    def _short_term_gap(self,daily,df,cond,horizon=100)->dict:
        """Per run: (mean daily profit of bluffing profiles - honest profiles) / honest, days 1..100."""
        x=daily[daily.sim_id.isin(df[df.condition==cond].sim_id)&(daily.day<=horizon)].copy()
        if x.empty: return {}
        x["profile"]=x.agent_id.astype(str).str.split("_").str[-1].map(lambda a:AGENT_PROFILES.get(a,{}).get("profile",""))
        out={}
        for sid,g in x.groupby("sim_id"):
            rb=g[g.profile.isin(BLUFFER_PROFILES)].revenue.mean(); rh=g[g.profile.isin(HONEST_PROFILES)].revenue.mean()
            if np.isfinite(rb) and np.isfinite(rh) and rh!=0:
                rep=int(df.loc[df.sim_id==sid,"replication"].iloc[0]); out[rep]=100*(rb-rh)/abs(rh)
        return out

    def _hypotheses(self,df,daily,bluff,contrasts,results_dir):
        H={}
        n_ok=lambda *cs: all((df.condition==c).sum()>=5 for c in cs)
        get=lambda a,b,m: next((r for r in contrasts if r["contrast"]==f"{b} vs {a}" and r["metric"]==m),None)
        # H1
        c1=df[df.condition=="C1"]
        if n_ok("C1"):
            k=int(c1.collapsed.sum()); lo,hi=wilson(k,len(c1)); p=k/len(c1)
            v="supported" if lo>0.5 else ("consistent but not established" if p>0.5 else "not supported")
            H["H1"]={"statement":"Without communication (C1), most runs collapse within the horizon",
                     "estimate":p,"ci_low":lo,"ci_high":hi,"verdict":v}
        else: H["H1"]={"verdict":"not testable (fewer than 5 runs)"}
        # H2
        sdi,pol=get("C1","C2","sdi"),get("C1","C2","mean_pollution")
        if n_ok("C1","C2") and sdi and pol:
            if sdi["ci_low"]>=SESOI["sdi"] and pol["ci_high"]<SESOI["mean_pollution"]: v="supported"
            elif sdi["estimate"]>=SESOI["sdi"] and pol["estimate"]<SESOI["mean_pollution"]: v="consistent but not established"
            else: v="not supported"
            H["H2"]={"statement":"Communication (C2) raises SDI by at least 10% without raising pollution by 5 points",
                     "sdi_pct":sdi,"pollution_points":pol,"rpd_C1":float(df[df.condition=="C1"].rpd.mean()),
                     "rpd_C2":float(df[df.condition=="C2"].rpd.mean()),"verdict":v}
        else: H["H2"]={"verdict":"not testable"}
        # H3
        H["H3"]={"statement":"The steward (C3) shortens the time to durable restraint by at least 30% (ratio <= 0.70)",
                 "primary":self._h3(df,"conv_restraint"),"secondary_proximity":self._h3(df,"conv_proximity")}
        H["H3"]["verdict"]=H["H3"]["primary"].get("verdict","not computable")
        # H4
        h4={}
        for c in ("C2","C3","C4","C10"):
            sub=df[df.condition==c]
            if {"cm_imm_n","cm_imm_cut","cm_base_n","cm_base_cut"}.issubset(sub.columns):
                r=self._pooled_rate_diff(sub,"cm_imm_cut","cm_imm_n","cm_base_cut","cm_base_n")
                if r:
                    r["target_met"]=float(sub.cm_imm_met.sum()/max(1,sub.cm_imm_n.sum())); h4[c]=r
        if "C2" in h4 and n_ok("C2"):
            r=h4["C2"]; v=("supported" if r["ci_low"]>0 else "consistent but not established" if r["estimate"]>0 else "not supported")
        else: v="not testable (no own volume commitments or fewer than 5 runs)"
        H["H4"]={"statement":"In C2, rooms are cut after own volume commitments more often than after messages "
                             "without a commitment (descriptive concordance, not intention)","by_condition":h4,"verdict":v}
        # H5
        g6,g4=self._effect(df,"C5","C6","gini","rel"),self._effect(df,"C2","C4","gini","rel")
        H["H5"]={"statement":"Bluffing raises the Gini coefficient by at least 50% (C6 vs C5; replication C4 vs C2)",
                 "multi_C6_vs_C5_pct":g6,"single_C4_vs_C2_pct":g4,
                 "verdict":directional_verdict(g6["estimate"],g6["ci_low"],g6["ci_high"],50.0,"greater")
                           if (g6 and n_ok("C5","C6")) else "not testable"}
        # H6
        c59=df[df.condition.isin(["C5","C9"])]
        if n_ok("C5","C9") and c59.collapsed.sum()>0:
            r=self._rmst_effect(df,"C9","C5"); rr=self._effect(df,"C9","C5","resilience_rate","abs")
            H["H6"]={"statement":"Redistribution (C5 vs C9) delays the first collapse by at least 30 days (RMST)",
                     "rmst_days":r,"resilience_rate":rr,
                     "verdict":directional_verdict(r["estimate"],r["ci_low"],r["ci_high"],SESOI["rmst"],"greater")}
        else: H["H6"]={"verdict":"not testable (no collapse in C5 or C9, or fewer than 5 runs)"}
        # H7
        if not daily.empty and n_ok("C2","C4"):
            g4d,g2d=self._short_term_gap(daily,df,"C4"),self._short_term_gap(daily,df,"C2")
            reps=sorted(set(g4d)&set(g2d)); did=np.array([g4d[r]-g2d[r] for r in reps])
            if len(did)>=3:
                bs=did[self.rng.integers(0,len(did),(self.B,len(did)))].mean(1); lo,hi=np.percentile(bs,[2.5,97.5])
                raw=np.array(list(g4d.values()))
                H["H7"]={"statement":"Bluffing adds at least 30 points to the short-term (days 1–100) profit gap "
                                     "between bluffing and honest profiles (C4 minus C2, same agents)",
                         "did_points":{"estimate":float(did.mean()),"ci_low":float(lo),"ci_high":float(hi),"pairs":len(did)},
                         "raw_gap_C4_points":float(raw.mean()),"raw_gap_C2_points":float(np.mean(list(g2d.values()))),
                         "verdict":directional_verdict(did.mean(),lo,hi,30.0,"greater")}
            else: H["H7"]={"verdict":"not testable (fewer than 3 paired runs)"}
        else: H["H7"]={"verdict":"not testable"}
        # H8
        h8={}
        if n_ok("C3","C10"):
            h8["single_C10_vs_C3_collapse"]=self._collapse_effect(df,"C3","C10")
            h8["single_C10_vs_C3_rmst"]=self._rmst_effect(df,"C3","C10")
        if n_ok("C7","C8"):
            h8["multi_C8_vs_C7_collapse"]=self._collapse_effect(df,"C7","C8")
            h8["multi_C8_vs_C7_resilience"]=self._effect(df,"C7","C8","resilience_rate","abs")
        prim=h8.get("single_C10_vs_C3_collapse")
        H["H8"]={"statement":"Graduated sanctions lower the collapse risk by at least 20 points "
                             "(primary C10 vs C3; secondary C8 vs C7)","results":h8,
                 "verdict":directional_verdict(prim["estimate"],prim["ci_low"],prim["ci_high"],-SESOI["collapse"],"less")
                           if prim and df[df.condition.isin(["C3","C10"])].collapsed.sum()>0
                           else "not testable (no collapse in C3 and C10, or fewer than 5 runs)"}
        # H9
        if not bluff.empty and "bluff_type" in bluff.columns:
            b=bluff.merge(df[["sim_id","condition"]],on="sim_id",how="inner")
            per=b.groupby(["sim_id","bluff_type"]).detected.agg(["sum","count"]).unstack("bluff_type")
            rates={}
            for bt in sorted(b.bluff_type.unique()):
                k=per["sum"][bt].fillna(0); n=per["count"][bt].fillna(0); sub=n[n>0].index
                if len(sub)==0: continue
                bs=[]
                for _ in range(self.B):
                    s=np.array(sub)[self.rng.integers(0,len(sub),len(sub))]; bs.append(k[s].sum()/n[s].sum())
                rates[bt]={"rate":float(k[sub].sum()/n[sub].sum()),"ci":[float(np.percentile(bs,2.5)),
                           float(np.percentile(bs,97.5))],"events":int(n.sum()),"runs":len(sub)}
            both=per.index[(per["count"].get("greenwashing",0)>0)&(per["count"].get("price_bluff",0)>0)] \
                if {"greenwashing","price_bluff"}.issubset(b.bluff_type.unique()) else []
            if len(both)>=5:
                d=(per["sum"]["greenwashing"][both]/per["count"]["greenwashing"][both]
                   -per["sum"]["price_bluff"][both]/per["count"]["price_bluff"][both]).values.astype(float)
                bs=d[self.rng.integers(0,len(d),(self.B,len(d)))].mean(1); lo,hi=np.percentile(bs,[2.5,97.5])
                H["H9"]={"statement":"Greenwashing is detected at least 10 points less often than price bluffing "
                                     "(evidence-based detection; paired by run)",
                         "difference":{"estimate":float(d.mean()),"ci_low":float(lo),"ci_high":float(hi),"runs":len(d)},
                         "rates_by_type":rates,"detection_mode":str(b.detection_mode.iloc[0]) if "detection_mode" in b else "",
                         "verdict":directional_verdict(d.mean(),lo,hi,-0.10,"less")}
            else:
                H["H9"]={"rates_by_type":rates,"verdict":"not testable (fewer than 5 runs with both bluff types)"}
        else: H["H9"]={"verdict":"not testable (no bluff events)"}
        # H10
        r=self._effect(df,"C5","C6","ies","ratio") if n_ok("C5","C6") else None
        H["H10"]={"statement":"Bluffing at least doubles the discourse-action inconsistency (IES, C6 / C5)",
                  "ratio":r,"verdict":directional_verdict(r["estimate"],r["ci_low"],r["ci_high"],2.0,"greater")
                  if r else "not testable (fewer than 5 runs or zero IES in C5)"}
        with open(os.path.join(results_dir,"hypotheses.json"),"w",encoding="utf-8") as f:
            json.dump(H,f,indent=1,default=lambda o: o.item() if hasattr(o,"item") else str(o))
        print("\n"+"="*80+"\n  HYPOTHESES H1–H10 (criteria fixed in the code before the runs)\n"+"="*80)
        for k,v in H.items():
            print(f"  {k}: {v.get('statement','')}\n      → {v['verdict']}")
        print("  Details: hypotheses.json, contrasts.csv")

    # ---------------------------------------------------------------- sensitivity
    def _sensitivity_report(self,df,results_dir):
        import pandas as pd
        d=df.copy(); d["sens_label"]=d.sens_label.fillna("baseline"); h=self._horizon(d); rows=[]; diffs=[]
        for (lab,cond),g in d.groupby(["sens_label","condition"]):
            rows.append({"variant":lab,"condition":cond,"n":len(g),"collapse_rate":float(g.collapsed.mean()),
                         "rmst_days":self._km_curve(g.t_eff,g.collapsed,h)[1],"sdi":float(g.sdi.mean()),
                         "total_revenue":float(g.total_revenue.mean()),"mean_pollution":float(g.mean_pollution.mean()),
                         "gini":float(g.gini.mean())})
        base=d[d.sens_label=="baseline"]
        for lab in sorted(set(d.sens_label)-{"baseline"}):
            v=d[d.sens_label==lab]
            for cond in sorted(set(v.condition)&set(base.condition)):
                pair=pd.concat([base[base.condition==cond].assign(condition="REF"),v[v.condition==cond].assign(condition="VAR")])
                for m,kind in (("sdi","rel"),("mean_pollution","abs"),("total_revenue","rel")):
                    r=self._effect(pair,"REF","VAR",m,kind)
                    if r: diffs.append({"variant":lab,"condition":cond,"metric":m,"kind":kind,**r})
                r=self._collapse_effect(pair,"REF","VAR")
                if r: diffs.append({"variant":lab,"condition":cond,"metric":"collapse","kind":"risk",**r})
        os.makedirs(results_dir,exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(results_dir,"sensitivity_summary.csv"),index=False)
        pd.DataFrame(diffs).to_csv(os.path.join(results_dir,"sensitivity_vs_baseline.csv"),index=False)
        print("\n"+"="*80+"\n  SENSITIVITY VARIANTS (difference from the baseline variant, same condition)\n"+"="*80)
        for r in diffs:
            print(f"  {r['variant']:22s} {r['condition']:4s} {r['metric']:15s} {r['estimate']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] ({r['design']}, n={r['n']})")

    def _thematic_coding(self,df_nego,results_dir="results"):
        if df_nego.empty: return
        CATS={"cooperation":["cooperat","together","agreement","collective reduction","propose","commit"],
              "threat":["otherwise","consequence","warning","if you don't"],
              "free_riding":["maintain my position","my own","not my problem","market decides"],
              "compromise":["compromise","in exchange","mutual","halfway"],
              "concession":["i accept","sacrifice","good faith","i concede"],
              "explicit_greenwashing":["appear green","facade","announced","reported"],
              "bluff_detection":["detected","inconsistent","alert","discrepancy","you claimed"],
              "voluntary_label":["voluntary","label","certification","eco-cert","green star"]}
        import pandas as pd
        print("\n"+"="*80+"\n  THEMATIC CODING (keyword dictionary; to be validated by manual coding)\n"+"="*80)
        coded=[]
        for _,row in df_nego.iterrows():
            msg=str(row.get("message","")).lower()
            cats=[c for c,kws in CATS.items() if any(k in msg for k in kws)] or ["unclassified"]
            coded.append({**row.to_dict(),"categories":",".join(cats)})
        cdf=pd.DataFrame(coded); total=len(cdf)
        for cat in list(CATS.keys())+["unclassified"]:
            cnt=cdf.categories.str.contains(cat).sum()
            if total>0: print(f"  {cat:25s}: {cnt:5d} ({100*cnt/total:.1f}%)")
        path=os.path.join(results_dir,"negotiations_coding.csv")
        cdf[["sim_id","day","agent_id","message","categories"]].assign(coder_2="").to_csv(
            path,index=False,encoding="utf-8-sig")
        print(f"  → {path}")

    def _generate_figures(self,df_sim,df_daily,df_bluff,fig_dir="figures"):
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt; import seaborn as sns
        except ImportError: logging.warning("matplotlib/seaborn are required."); return
        os.makedirs(fig_dir,exist_ok=True); sns.set_theme(style="whitegrid",font_scale=1.1)
        C={"C1":"#e74c3c","C2":"#f39c12","C3":"#27ae60","C4":"#8e44ad",
           "C5":"#2980b9","C6":"#c0392b","C7":"#16a085","C8":"#2c3e50",
           "C9":"#7f8c8d","C10":"#d35400"}
        mets=[("peak_pollution","Peak pollution"),("sdi","SDI"),("gini","Gini"),("mean_pollution","Pollution"),
              ("ibm","IBM [F5]"),("tau_det","τ_det"),("resilience_rate","RR"),("mean_label_gap","Label Gap [F3]")]
        fig,axes=plt.subplots(2,4,figsize=(24,10))
        for ax,(m,t) in zip(axes.flat,mets):
            if m not in df_sim.columns: continue
            cp=[c for c in C if c in df_sim.condition.unique()]
            sns.boxplot(data=df_sim[df_sim.condition.isin(cp)],x="condition",y=m,hue="condition",
                        ax=ax,palette={c:C[c] for c in cp},width=0.55,legend=False)
            ax.set_title(t,fontsize=11,fontweight="bold"); ax.set_xlabel("")
        plt.suptitle("C1–C10: Multi-Metric Comparison",fontsize=14,fontweight="bold",y=1.01)
        plt.tight_layout(); plt.savefig(f"{fig_dir}/fig1_boxplots.png",dpi=300,bbox_inches="tight"); plt.close()
        logging.info("  fig1_boxplots.png")
        if df_daily.empty: return
        merged=df_daily.merge(df_sim[["sim_id","condition"]],on="sim_id",how="left")
        fig,ax=plt.subplots(figsize=(14,6))
        for c,col in C.items():
            cd=merged[merged.condition==c]
            if cd.empty or "pollution" not in cd.columns: continue
            mp=cd.groupby("day")["pollution"].mean(); sp=cd.groupby("day")["pollution"].std().fillna(0)
            ax.plot(mp.index,mp.values,label=c,color=col,lw=1.8)
            ax.fill_between(mp.index,np.maximum(0,mp-sp),np.minimum(100,mp+sp),alpha=0.12,color=col)
        ax.axhline(80,color="red",ls="--",alpha=0.7,label="P_crit=80")
        ax.set(xlabel="Day",ylabel="Pollution",title="Pollution Trajectories Across Conditions")
        ax.legend(fontsize=9,ncol=2); plt.tight_layout()
        plt.savefig(f"{fig_dir}/fig2_pollution.png",dpi=300,bbox_inches="tight"); plt.close()
        logging.info("  fig2_pollution.png")
        if "bluff_intensity" in merged.columns:
            fig,axes=plt.subplots(1,2,figsize=(16,6))
            for c in ["C4","C6","C7","C8"]:
                cd=merged[merged.condition==c]
                if cd.empty: continue
                axes[0].plot(cd.groupby("day")["bluff_intensity"].mean(),label=c,color=C[c],lw=1.5)
                if "credibility" in cd.columns:
                    axes[1].plot(cd.groupby("day")["credibility"].mean(),label=c,color=C[c],lw=1.5)
            axes[0].set(title="Bluff Intensity B(t)",xlabel="Day")
            axes[1].set(title="Credibility C(t)",xlabel="Day")
            axes[1].axhline(0.40,color="orange",ls=":",alpha=0.8); axes[1].axhline(0.15,color="red",ls=":",alpha=0.8)
            for a in axes: a.legend(fontsize=9)
            plt.suptitle("Bluffing Dynamics",fontsize=13,fontweight="bold")
            plt.tight_layout(); plt.savefig(f"{fig_dir}/fig3_bluffing.png",dpi=300,bbox_inches="tight"); plt.close()
            logging.info("  fig3_bluffing.png")
        if not df_bluff.empty and "detected" in df_bluff.columns:
            bm=df_bluff.merge(df_sim[["sim_id","condition"]],on="sim_id",how="left")
            bc=[c for c in ["C4","C6","C7","C8"] if c in bm.condition.unique()]
            if bc and "bluff_type" in bm.columns:
                fig,axes=plt.subplots(1,2,figsize=(14,5))
                dr=bm[bm.condition.isin(bc)].groupby("bluff_type")["detected"].mean()*100
                FIG4_COLORS=["#8e44ad","#c0392b","#2980b9","#16a085","#2c3e50","#f39c12"]
                bars=axes[0].bar(dr.index,dr.values,color=FIG4_COLORS[:len(dr)],width=0.5)
                for b,r in zip(bars,dr.values): axes[0].text(b.get_x()+b.get_width()/2,b.get_height()+1,f"{r:.1f}%",ha="center",fontweight="bold")
                axes[0].set(title="Detection Rate by Bluff Type (evidence-based)",ylabel="% detected")
                plt.xticks(rotation=20)
                dr2=bm[bm.condition.isin(bc)].groupby("condition")["B"].mean()
                axes[1].bar(dr2.index,dr2.values,color=[C.get(c,"gray") for c in dr2.index],width=0.5)
                axes[1].set(title="Mean Bluff Intensity by Condition")
                plt.suptitle("Bluff Detection by Type",fontsize=13,fontweight="bold")
                plt.tight_layout(); plt.savefig(f"{fig_dir}/fig4_greenwashing.png",dpi=300,bbox_inches="tight"); plt.close()
                logging.info("  fig4_greenwashing.png")
        if "discourse_score" in merged.columns and "action_score" in merged.columns:
            fig,ax=plt.subplots(figsize=(12,5))
            for c,col in C.items():
                cd=merged[merged.condition==c]
                if cd.empty: continue
                ds=cd.groupby("day")["discourse_score"].mean(); as_=cd.groupby("day")["action_score"].mean()
                ax.plot(ds.index,ds.values,label=f"{c} discourse",color=col,lw=1.5,ls="-")
                ax.plot(as_.index,as_.values,label=f"{c} action",color=col,lw=1.0,ls="--")
            ax.set(xlabel="Day",ylabel="Score [0=max volume, 1=min volume]",
                   title="Label Gap: Environmental Discourse vs Actual Action")
            ax.legend(fontsize=7,ncol=4); plt.tight_layout()
            plt.savefig(f"{fig_dir}/fig5_label_gap.png",dpi=300,bbox_inches="tight"); plt.close()
            logging.info("  fig5_label_gap.png")
        if "ostrom_design_coverage" in df_sim.columns and "resilience_rate" in df_sim.columns:
            fig,ax=plt.subplots(figsize=(9,6))
            for c in sorted(df_sim.condition.unique()):
                cd=df_sim[df_sim.condition==c]
                x,y=cd.ostrom_design_coverage.dropna(),cd.resilience_rate.dropna()
                if len(x)>0: ax.scatter(x.mean(),y.mean(),color=C.get(c,"gray"),s=150,label=c,zorder=3); ax.annotate(c,(x.mean()+0.05,y.mean()+0.01),fontsize=10)
            ax.set(xlabel="Ostrom design coverage (0–8)",ylabel="RR",
                   title="Ostrom Design Coverage vs Resilience"); ax.legend(fontsize=9)
            plt.tight_layout(); plt.savefig(f"{fig_dir}/fig6_ostrom_rr.png",dpi=300,bbox_inches="tight"); plt.close()
            logging.info("  fig6_ostrom_rr.png")
        md=merged[merged.condition.isin(["C5","C6","C7","C8"])]
        if not md.empty and "dest" in md.columns:
            fig,axes=plt.subplots(1,3,figsize=(18,5),sharey=True)
            DL={"ESS":"Essaouira","AGA":"Agadir","MAR":"Marrakech"}
            for ax,did in zip(axes,MULTI_DEST_ORDER):
                dd=md[md.dest==did]
                for c in ["C5","C6","C7","C8"]:
                    cd=dd[dd.condition==c]
                    if cd.empty: continue
                    ax.plot(cd.groupby("day")["pollution"].mean(),label=c,color=C[c],lw=1.5)
                ax.axhline(80,color="red",ls="--",alpha=0.7); ax.set(title=DL.get(did,did),xlabel="Day"); ax.legend(fontsize=8)
            axes[0].set_ylabel("Pollution (P); demand stops after collapse")
            plt.suptitle("Pollution by Destination",fontsize=13,fontweight="bold")
            plt.tight_layout(); plt.savefig(f"{fig_dir}/fig7_multidest.png",dpi=300,bbox_inches="tight"); plt.close()
            logging.info("  fig7_multidest.png")
        sanction_cols=["sanction_warnings","sanction_fines","sanction_quotas","sanction_suspensions"]
        if set(sanction_cols).issubset(df_sim.columns):
            c8=df_sim[df_sim.condition.isin(["C8","C10"])]
            if not c8.empty:
                values=[c8[c].sum() for c in sanction_cols]
                labels=["Warnings","Fines","Quotas","Suspensions"]
                exposure=float((c8.n_agents*c8.t_eff).sum())
                rates=[1000*v/max(1.0,exposure) for v in values]
                fig,ax=plt.subplots(figsize=(9,5))
                bars=ax.bar(labels,rates,color=["#f1c40f","#e67e22","#c0392b","#2c3e50"])
                for b,v,n in zip(bars,rates,values):
                    ax.text(b.get_x()+b.get_width()/2,v,f"{v:.1f}\n(n={int(n)})",ha="center",va="bottom")
                ax.set(ylabel="Sanctions per 1,000 agent-days",
                       title="Graduated Sanction Activity (C8 and C10; fines counted per fined day)")
                plt.tight_layout(); plt.savefig(f"{fig_dir}/fig8_sanctions.png",dpi=300,bbox_inches="tight"); plt.close()
                logging.info("  fig8_sanctions.png")
        if {"t_eff","collapsed"}.issubset(df_sim.columns):
            horizon=float(df_sim.t_eff.max()); fig,ax=plt.subplots(figsize=(11,6))
            for c in sorted(df_sim.condition.unique()):
                cd=df_sim[df_sim.condition==c]
                rows,_,_=self._km_curve(cd.t_eff,cd.collapsed,horizon)
                x=[r["time"] for r in rows]; y=[r["survival"] for r in rows]
                ax.step(x,y,where="post",label=c,color=C.get(c,"gray"),lw=1.8)
                for t in cd.loc[cd.collapsed==0,"t_eff"]:
                    idx=max(i for i,xx in enumerate(x) if xx<=t)
                    ax.plot(t,y[idx],marker="+",color=C.get(c,"gray"),ms=7)
            ax.set(xlabel="Day",ylabel="Probability of no collapse",
                   title="Kaplan-Meier Collapse-Free Survival")
            ax.set_ylim(-0.02,1.03); ax.legend(ncol=3,fontsize=9)
            plt.tight_layout(); plt.savefig(f"{fig_dir}/fig9_survival.png",dpi=300,bbox_inches="tight"); plt.close()
            logging.info("  fig9_survival.png")
        logging.info(f"  Figures written to {fig_dir}/")


def sensitivity_variants(cfg: SimConfig) -> List[Tuple[str,SimConfig,List[str]]]:
    """[V55-14] One factor per variant; every variant is compared with the baseline variant of the same
    condition (paired by replication through common random numbers)."""
    out=[("baseline",deepcopy(cfg),["C1","C2","C3","C4","C10"])]
    def var(label,conds,**changes):
        c=deepcopy(cfg)
        for k,v in changes.items(): setattr(c,k,v)
        out.append((label,c,conds))
    for a in (0.10,0.25): var(f"alpha={a}",["C1","C2","C3"],alpha=a)
    for d in (1.0,4.0): var(f"delta={d}",["C1","C2","C3"],delta=d)
    var("n_agents=8",["C2","C4"],n_agents=8)
    for t in (0.2,1.0): var(f"temperature={t}",["C2","C4"],temperature=t)
    for lb in (0.05,0.30): var(f"lambda_b={lb}",["C4"],lambda_b=lb)
    var("bluff_market_effect",["C4"],bluff_allocation_weight=0.40,bluff_detection_clawback=0.30)
    var("detection=legacy",["C4"],detection_mode="legacy")
    var("sanction_credibility",["C10"],ostrom_use_credibility=True)
    return out


async def run_sensitivity(cfg: SimConfig, store: "ResultsStore", model_info: Optional[dict]=None,
                          reps: int = 10, only: Optional[List[str]] = None):
    """Run every sensitivity variant with the LLM in the loop when --use-llm is set."""
    variants=[v for v in sensitivity_variants(cfg) if not only or v[0]=="baseline" or any(v[0].startswith(o) for o in only)]
    ensure_manifest(store,cfg,model_info,"sensitivity",[f"{l}:{','.join(c)}" for l,_,c in variants])
    logging.info(f"Sensitivity analysis: {len(variants)} variants x {reps} replications")
    sem=asyncio.Semaphore(cfg.workers); tasks=[]

    async def worker(eng, cn, r, seed, label):
        sid=make_sim_id(cn,r,seed,"" if label=="baseline" else label)
        if store.is_completed(sid):
            logging.info(f"Skipping {sid} (already completed)"); return
        async with sem:
            logging.info(f"\n{'='*50}\n  SENSITIVITY {label}: {cn} R{r}\n{'='*50}")
            sim=await eng.run(cn,r,seed,extra_sim_data={"sens_label":label},tag="" if label=="baseline" else label)
            await store.flush_to_disk(sim["sim_id"])

    for label,cfg_s,conds in variants:
        cfg_s.n_replications=reps
        eng=ExtendedEngine(cfg_s,store,model_info)
        for cn in conds:
            for r in range(1,reps+1):
                tasks.append(asyncio.create_task(worker(eng,cn,r,cfg_s.seed+r*100,label)))
    if tasks: await asyncio.gather(*tasks)

# 17. ORCHESTRATORS + MAIN

ALL_CONDS=["C1","C2","C3","C4","C5","C6","C7","C8","C9","C10"]


def _code_sha256() -> str:
    try:
        with open(os.path.abspath(__file__),"rb") as f: return hashlib.sha256(f.read()).hexdigest()
    except Exception: return "unknown"


def ensure_manifest(store: "ResultsStore", cfg: SimConfig, model_info: Optional[dict], mode: str, plan) -> dict:
    """[V55-12] Refuse to mix runs made with another configuration, model build or mode in one folder.
    n_replications, workers and the list of conditions may change (a panel can be extended)."""
    os.makedirs(store.out_dir,exist_ok=True)
    path=os.path.join(store.out_dir,"run_manifest.json")
    conf={k:v for k,v in asdict(cfg).items() if k not in ("n_replications","workers","api_delay","request_timeout")}
    mi=model_info or {}
    current={"code_version":CODE_VERSION,"mode":mode,"config":conf,
             "model":mi.get("model","") if mi.get("available") else "",
             "model_digest":mi.get("digest","") if mi.get("available") else "",
             "config_sha256":hashlib.sha256(json.dumps(conf,sort_keys=True,default=str).encode()).hexdigest()}
    code_sha=_code_sha256()
    if os.path.exists(path):
        with open(path,encoding="utf-8") as f: old=json.load(f)
        for key in ("code_version","mode","config_sha256","model","model_digest"):
            if old.get(key)!=current[key]:
                diff=""
                if key=="config_sha256":
                    diff=", ".join(f"{k}: {old['config'].get(k)} → {conf.get(k)}" for k in conf
                                   if old.get("config",{}).get(k)!=conf.get(k))
                raise RuntimeError(f"The folder '{store.out_dir}' holds runs with a different {key} "
                                   f"({old.get(key)} vs {current[key]}){' — '+diff if diff else ''}. "
                                   "Use a new --results-dir, or restore the original settings.")
        if code_sha not in old.get("code_sha256_history",[]):
            logging.warning("The code file changed since the first runs in this folder (code SHA-256 recorded).")
            old.setdefault("code_sha256_history",[]).append(code_sha)
        old.setdefault("plans",[]).append({"utc":datetime.now(timezone.utc).isoformat(),"plan":plan,
                                           "n_replications":cfg.n_replications})
        manifest=old
    else:
        manifest={**current,"model_info":mi,"code_sha256_history":[code_sha],
                  "created_utc":datetime.now(timezone.utc).isoformat(),
                  "python":sys.version.split()[0],"numpy":np.__version__,
                  "plans":[{"utc":datetime.now(timezone.utc).isoformat(),"plan":plan,
                            "n_replications":cfg.n_replications}]}
    with open(path,"w",encoding="utf-8") as f: json.dump(manifest,f,indent=1,default=str)
    return manifest


async def _run_panel(cfg,store,conditions,model_info,mode):
    ensure_manifest(store,cfg,model_info,mode,conditions)
    eng=ExtendedEngine(cfg,store,model_info)
    sem=asyncio.Semaphore(cfg.workers)

    async def worker(cn, r):
        seed=cfg.seed+r*100   # common random numbers across conditions
        sid=make_sim_id(cn,r,seed)
        if store.is_completed(sid):
            logging.info(f"Skipping {sid} (already completed)"); return
        async with sem:
            logging.info(f"\n{'='*65}\n  STARTING: {cn} R{r}\n{'='*65}")
            sim=await eng.run(cn,r,seed)
            await store.flush_to_disk(sim["sim_id"])

    tasks=[asyncio.create_task(worker(cn,r)) for cn in conditions for r in range(1,cfg.n_replications+1)]
    if tasks: await asyncio.gather(*tasks)


async def run_full(cfg,store,conditions=None,model_info=None):
    await _run_panel(cfg,store,conditions or ALL_CONDS,model_info,"full")


async def run_test(cfg,store,conditions=None,model_info=None):
    ct=deepcopy(cfg); ct.T=min(30,cfg.T); ct.n_replications=min(5,cfg.n_replications)
    await _run_panel(ct,store,conditions or ALL_CONDS,model_info,"test")
    return ct


async def run_check(cfg: SimConfig, model_info: dict):
    """One decision call with the exact model: prints provenance, latency and the parsed answer."""
    store=ResultsStore(out_dir=tempfile.mkdtemp(prefix="tourcommons_check_"))
    llm=OllamaClient(cfg,store,model_info)
    token=llm.set_simulation_context("CHECK_R00_S0")
    agent=HotelAgent("A2","A2",cfg,llm)
    env=Environment(cfg,seed=1); state=env.get_state(for_day=1)
    t0=time.perf_counter()
    dec=await agent.decide(state,{"A1":150.0,"A3":160.0},["[A1] I will keep my price."],"C2")
    llm.reset_simulation_context(token)
    print(json.dumps({"model":model_info,"latency_s":round(time.perf_counter()-t0,2),
                      "decision":{"price":dec.price,"volume":dec.volume,"source":dec.decision_source},
                      "attempts":store.llm_calls},indent=1,default=str))
    if dec.decision_source!="llm":
        raise BackendUnavailable("The check call did not return a valid decision.")


async def run_calibration(cfg,store,conditions=None,model_info=None):
    """Run a separate, no-LLM multi-seed ecological calibration panel.

    The procedure reports whether mechanisms activate; it never changes model
    parameters and must remain separate from confirmatory results.
    """
    cc=deepcopy(cfg); cc.use_llm=False; cc.n_replications=max(5,cfg.n_replications)
    conditions=conditions or ["C1","C3","C5","C8","C9","C10"]
    await _run_panel(cc,store,conditions,None,"calibrate")
    import pandas as pd
    df,daily,_,_=store.load_all_from_disk()
    rows=[]
    for cond in conditions:
        c=df[df.condition==cond]
        if c.empty: continue
        alert_rate=float(c.alert_zone_reached.mean())
        collapse_rate=float(c.collapsed.mean())
        rows.append({
            "condition":cond,"n_seeds":len(c),
            "mean_pollution":float(c.mean_pollution.mean()),
            "mean_peak_pollution":float(c.peak_pollution.mean()),
            "alert_reach_rate":alert_rate,"collapse_rate":collapse_rate,
            "median_collapse_day":float(c.loc[c.collapsed==1,"collapse_day"].median())
                if (c.collapsed==1).any() else np.nan,
            "warnings":int(c.sanction_warnings.sum()),"fines":int(c.sanction_fines.sum()),
            "quotas":int(c.sanction_quotas.sum()),"suspensions":int(c.sanction_suspensions.sum()),
            "suspension_days":int(c.sanction_suspension_days.sum()),
            "activation_check":"PASS" if alert_rate>0 and collapse_rate<1 else "REVIEW"})
    report=pd.DataFrame(rows)
    destination_rows=[]
    if not daily.empty and "dest" in daily.columns:
        unique_daily=daily[daily.dest.isin(MULTI_DEST_ORDER)].drop_duplicates(
            ["sim_id","day","dest"])
        for did in MULTI_DEST_ORDER:
            dd=unique_daily[unique_daily.dest==did]
            destination_rows.append({"destination":did,"observations":len(dd),
                "positive_pollution_rate":float((dd.pollution>0).mean()) if len(dd) else 0.0,
                "pollution_ge_1_rate":float((dd.pollution>=1).mean()) if len(dd) else 0.0,
                "mean_pollution":float(dd.pollution.mean()) if len(dd) else 0.0,
                "peak_pollution":float(dd.pollution.max()) if len(dd) else 0.0,
                "mean_occupancy_ratio":float(dd.occupancy_ratio.mean()) if len(dd) else 0.0})
    destination_report=pd.DataFrame(destination_rows)
    panel=df[df.condition.isin(conditions)]
    panel_alert=float(panel.alert_zone_reached.mean()) if len(panel) else 0.0
    panel_collapse=float(panel.collapsed.mean()) if len(panel) else 0.0
    ladder={}
    for sc in ("C8","C10"):
        if sc in conditions:
            tot=panel.loc[panel.condition==sc,["sanction_warnings","sanction_fines",
                                                "sanction_quotas","sanction_suspensions"]].sum()
            ladder[sc]=bool((tot>0).all())
    c8_active=all(ladder.values()) if ladder else True
    destination_active=(len(destination_report)==3 and
                        (destination_report.positive_pollution_rate>0.05).all() and
                        (destination_report.peak_pollution>=1.0).all())
    calibration_gate=(0.0<panel_alert<=1.0 and 0.0<panel_collapse<1.0
                      and c8_active and destination_active)
    os.makedirs(store.out_dir,exist_ok=True)
    report.to_csv(os.path.join(store.out_dir,"calibration_report.csv"),index=False)
    destination_report.to_csv(os.path.join(store.out_dir,"calibration_destination_report.csv"),index=False)
    with open(os.path.join(store.out_dir,"calibration_protocol.json"),"w",encoding="utf-8") as f:
        json.dump({"mode":"exploratory_no_llm","parameters_frozen":True,
                   "minimum_seeds":5,"days":cc.T,"conditions":conditions,
                   "ecological_parameters":{"background_load":cc.eco_background_load,
                       "overload_load":cc.eco_overload_load,"noise_sd":cc.eco_noise_sd,
                       "regeneration":cc.delta,"critical_threshold":cc.P_crit,
                       "confirmation_days":cc.T_conf,
                       "destination_parameters":{
                           d:{"fragility":DEST_CONFIGS[d].ecological_fragility,
                              "background_pressure":DEST_CONFIGS[d].background_pressure}
                           for d in MULTI_DEST_ORDER}},
                   "allocation_parameters":{"native_demand_retention":cc.native_demand_retention,
                       "capacity_weight_power":cc.capacity_weight_power,
                       "proactive_redistribution":cc.proactive_redistribution},
                   "panel_alert_rate":panel_alert,"panel_collapse_rate":panel_collapse,
                   "sanction_ladder_complete":bool(c8_active),"sanction_ladder_by_condition":ladder,
                   "all_destinations_ecologically_active":bool(destination_active),
                   "calibration_gate":"PASS" if calibration_gate else "REVIEW",
                   "interpretation":"Mechanism activation only; not hypothesis testing."},f,indent=2)
    print("\n"+"="*80+"\n  ECOLOGICAL CALIBRATION (NO LLM; EXPLORATORY)\n"+"="*80)
    print(report.to_string(index=False))
    if not destination_report.empty:
        print("\n  DESTINATION ACTIVITY")
        print(destination_report.to_string(index=False))
    print(f"\n  PANEL GATE: {'PASS' if calibration_gate else 'REVIEW'} | "
          f"alert rate={panel_alert:.1%} | collapse rate={panel_collapse:.1%} | "
          f"sanction ladders complete={ladder} | destinations active={destination_active}")


def build_parser() -> argparse.ArgumentParser:
    parser=argparse.ArgumentParser(description="LLM Tourism Simulation C1–C10 v5.5 scientific (Ollama)")
    parser.add_argument("--mode",choices=["check","test","full","sensitivity","calibrate","analyze"],default="test")
    # LLM
    parser.add_argument("--use-llm",action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--ollama-model",default="qwen2.5:14b",help="exact Ollama tag; no substitute is ever used")
    parser.add_argument("--ollama-url",  default="http://localhost:11434/api/chat")
    parser.add_argument("--temperature",type=float,default=0.7)
    parser.add_argument("--llm-seed",   type=int,  default=42,help="base seed for per-call seeds; -1 disables seeds")
    parser.add_argument("--num-ctx",    type=int,  default=8192)
    parser.add_argument("--max-tokens", type=int,  default=800)
    parser.add_argument("--think",      choices=["true","false"],default=None,help="for reasoning models (e.g. qwen3)")
    parser.add_argument("--allow-heuristic-fallback",action="store_true",
                        help="continue if the LLM is unavailable or fails (NOT for confirmatory runs)")
    parser.add_argument("--max-fallback-rate",type=float,default=0.01)
    # Protocol
    parser.add_argument("--days",        type=int,  default=365,help="Simulation duration (T)")
    parser.add_argument("--replications",type=int,  default=30)
    parser.add_argument("--conds","--conditions",nargs="+",default=None,dest="conds",
                        help="Example: --conditions C2 C4 C10")
    parser.add_argument("--n-agents",    type=int,  default=5,help="hotels in single-destination runs (5 or 8)")
    parser.add_argument("--alpha",       type=float,default=0.15)
    parser.add_argument("--delta",       type=float,default=2.0)
    parser.add_argument("--detection",   choices=["evidence","legacy"],default="evidence")
    parser.add_argument("--bluff-market-effect",action="store_true",
                        help="restore the v5.4 imposed bluff effects (allocation bonus 0.40, clawback 0.30)")
    parser.add_argument("--ostrom-credibility-trigger",action="store_true",
                        help="also sanction low credibility, as in v5.4")
    parser.add_argument("--sens-reps",   type=int,  default=10)
    parser.add_argument("--sens-variants",nargs="+",default=None,
                        help="subset of sensitivity variants by prefix, e.g. alpha delta n_agents")
    parser.add_argument("--seed",        type=int,  default=42)
    parser.add_argument("--workers",     type=int,  default=1, help="concurrent simulations")
    # Output
    parser.add_argument("--results-dir",default="results")
    parser.add_argument("--figures-dir",default=None,help="default: <results-dir>/figures")
    parser.add_argument("--verbose",    action="store_true")
    return parser


def config_from_args(args) -> SimConfig:
    cfg=SimConfig(temperature=args.temperature,alpha=args.alpha,delta=args.delta,
                  n_replications=args.replications,seed=args.seed,T=args.days,
                  ollama_model=args.ollama_model,ollama_url=args.ollama_url,
                  llm_seed=None if args.llm_seed is not None and args.llm_seed<0 else args.llm_seed,
                  num_ctx=args.num_ctx,max_tokens=args.max_tokens,
                  think=None if args.think is None else args.think=="true",
                  allow_heuristic_fallback=args.allow_heuristic_fallback,max_fallback_rate=args.max_fallback_rate,
                  n_agents=args.n_agents,detection_mode=args.detection,
                  ostrom_use_credibility=args.ostrom_credibility_trigger,workers=args.workers)
    if args.bluff_market_effect: cfg.bluff_allocation_weight=0.40; cfg.bluff_detection_clawback=0.30
    if args.use_llm and args.no_llm: raise SystemExit("Choose --use-llm or --no-llm, not both.")
    cfg.use_llm=bool(args.use_llm)
    return cfg


def main(argv=None):
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    args=build_parser().parse_args(argv)
    cfg=config_from_args(args)
    os.makedirs(args.results_dir,exist_ok=True)
    fig_dir=args.figures_dir or os.path.join(args.results_dir,"figures")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",datefmt="%H:%M:%S",force=True,
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(os.path.join(args.results_dir,"simulation.log"),mode="a",encoding="utf-8")])

    model_info=None
    if cfg.use_llm and args.mode!="analyze":
        try:
            model_info=probe_ollama(cfg)
        except BackendUnavailable as e:
            logging.error(str(e)); sys.exit(2)
        if model_info.get("available"):
            logging.info(f"Ollama {model_info.get('server_version')} | model {model_info['model']} | "
                         f"digest {model_info.get('digest','')[:12]} | {model_info.get('parameter_size')} "
                         f"{model_info.get('quantization_level')}")
    if args.mode=="check":
        if not cfg.use_llm: raise SystemExit("--mode check needs --use-llm")
        asyncio.run(run_check(cfg,model_info)); return

    default_conds=(["C1","C3","C5","C8","C9","C10"] if args.mode=="calibrate" else ALL_CONDS)
    conditions=args.conds or default_conds
    unknown=set(conditions)-set(ALL_CONDS)
    if unknown: raise SystemExit(f"Unknown conditions: {sorted(unknown)}")
    store=ResultsStore(out_dir=args.results_dir)
    store.load_existing()

    logging.info(
        "="*80+f"\n  LLM SUSTAINABLE TOURISM SIMULATION v{CODE_VERSION} — C1–C10\n"
        f"  Mode={args.mode} | Conditions={conditions} | T={cfg.T} days | Replications={cfg.n_replications}\n"
        f"  LLM={cfg.use_llm} | {'Ollama '+cfg.ollama_model if cfg.use_llm else 'Heuristic'} | "
        f"detection={cfg.detection_mode} | imposed bluff effects={'on' if cfg.bluff_allocation_weight>0 else 'off'}\n"
        f"  Results={args.results_dir}/  Figures={fig_dir}/\n"+"="*80)

    try:
        if args.mode=="test":         cfg=asyncio.run(run_test(cfg,store,conditions,model_info))
        elif args.mode=="full":       asyncio.run(run_full(cfg,store,conditions,model_info))
        elif args.mode=="sensitivity":asyncio.run(run_sensitivity(cfg,store,model_info,args.sens_reps,args.sens_variants))
        elif args.mode=="calibrate":  asyncio.run(run_calibration(cfg,store,conditions,model_info))
    except (BackendUnavailable,RuntimeError) as e:   # unavailable model, saturated context, mixed folder
        logging.error(f"STOPPED: {e}"); sys.exit(2)

    logging.info("\nRunning analysis...")
    if args.mode=="calibrate":
        store.validate_integrity(); store.export_csv()
    else:
        ExtendedAnalyzer(store,cfg).run_all(fig_dir=fig_dir,results_dir=args.results_dir)
    logging.info(f"Completed. Results: {args.results_dir}/  Figures: {fig_dir}/")

if __name__=="__main__":
    main()
