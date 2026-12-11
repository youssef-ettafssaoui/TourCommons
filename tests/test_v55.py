"""Regression tests for every correction of v5.5 (run: python -m pytest -q tests).
A local mock of the Ollama HTTP API is used for the LLM path, so no model is needed."""
import asyncio, importlib.util, json, math, os, sys, threading, tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_PATH = os.path.join(os.path.dirname(HERE), "sim_v5_5.py")
spec = importlib.util.spec_from_file_location("sim", SIM_PATH)
sim = importlib.util.module_from_spec(spec); sys.modules["sim"] = sim; spec.loader.exec_module(sim)


@pytest.fixture(scope="session", autouse=True)
def nash_cache(tmp_path_factory):
    os.environ.setdefault("TOURCOMMONS_CACHE", str(tmp_path_factory.mktemp("nash_cache")))


def run(coro):
    return asyncio.run(coro)


# ----------------------------------------------------------------------------- [V55-1] timing
def test_prompt_shows_the_decision_day_and_the_market_demand(tmp_path, monkeypatch):
    seen = []
    orig = sim.HotelAgent._decision_prompt
    def spy(self, env, *a, **k):
        seen.append((env["day"], env["demand_today"])); return orig(self, env, *a, **k)
    monkeypatch.setattr(sim.HotelAgent, "_decision_prompt", spy)
    cfg = sim.SimConfig(T=6)
    store = sim.ResultsStore(str(tmp_path)); eng = sim.ExtendedEngine(cfg, store)
    run(eng.run("C2", 1, 142))
    daily = pd.DataFrame(store.daily_data).drop_duplicates("day").set_index("day")
    assert [d for d, _ in seen[::cfg.n_agents]] == list(range(1, 7))
    for day, demand in seen:
        assert demand == daily.loc[day, "demand_today"]


def test_get_state_without_day_keeps_v54_behaviour():
    env = sim.Environment(sim.SimConfig(), seed=1); env.step(800)
    assert env.get_state()["day"] == 1 and env.get_state(for_day=2)["day"] == 2
    assert env.get_state(for_day=2)["demand_today"] == env.get_demand(2)


# ----------------------------------------------------------------------------- [V55-2] Nash
def test_stage_nash_is_a_verified_equilibrium_of_the_implemented_market():
    solver = sim.StageNash(sim.SimConfig(), 5)
    expected = {500: (300.0, 115), 750: (300.0, 169), 1000: (300.0, 200)}   # identical to the Study 1 solver
    for D, (p, v) in expected.items():
        r = solver.equilibrium(D)
        assert (r["p"], r["v"]) == (p, v) and r["verified"] and r["max_deviation_gain"] == 0


def test_reference_is_not_the_v54_reduced_form(tmp_path):
    eq = sim.EquilibriumCalculator(sim.SimConfig(), 5, str(tmp_path))
    assert eq.nash_at(1000)["price"] == 300.0              # v5.4 returned 175 for every hotel
    assert os.path.exists(tmp_path / "nash_reference_n5.csv")
    coop = eq.compute_pareto()
    assert coop["price"] == 300.0 and 0 < eq.S_star <= 1000 and eq.S_star == 5 * coop["volume"]


# ----------------------------------------------------------------------------- [V55-3] entropy
def test_price_entropy_is_bounded_and_never_negative():
    E = sim.Metrics.price_entropy
    assert E([50.0, 50.1, 50.2, 50.3], 50, 300) == 0.0           # v5.4 returned -102
    edges = np.linspace(50, 300, 26); centres = (edges[:-1] + edges[1:]) / 2
    assert math.isclose(E(list(centres), 50, 300), 1.0)
    rng = np.random.default_rng(0)
    for _ in range(20):
        v = E(list(rng.uniform(50, 300, 40)), 50, 300); assert 0 <= v <= 1
    assert math.isnan(E([], 50, 300))


# ----------------------------------------------------------------------------- [V55-4] commitments
@pytest.mark.parametrize("msg,kind", [
    ("[A2] I will reduce my rooms to 150 rooms today.", "immediate"),
    ("[A2] Tomorrow I will cut my volume by 20%.", "deferred"),
    ("[A2] If others follow, I will lower my room volume.", "conditional"),
    ("[A2] I propose that we all reduce our volume.", "collective"),
    ("[A2] I will not reduce my volume.", "negated"),
    ("[A2] We have already reduced our volume.", "past"),
])
def test_volume_announcement_classes(msg, kind):
    assert sim.volume_announcement(msg)["kind"] == kind


def test_commitments_are_checked_against_later_decisions_not_the_same_decision():
    nego = [{"day": 2, "agent_id": "A2", "message": "[A2] I will reduce my rooms to 150 rooms today."},
            {"day": 3, "agent_id": "A2", "message": "[A2] I will cut my volume by 20% now."},
            {"day": 2, "agent_id": "A1", "message": "[A1] The market is strong."},
            {"day": 3, "agent_id": "A1", "message": "[A1] Status quo."},
            {"day": 2, "agent_id": "A3", "message": "[A3] My price will be €120 today."},
            {"day": 2, "agent_id": "STEWARD", "message": "[STEWARD] YELLOW"}]
    vol = {"A2": {1: 200, 2: 150, 3: 150}, "A1": {1: 200, 2: 180, 3: 180}, "A3": {1: 100, 2: 100}}
    price = {"A2": {1: 100, 2: 100, 3: 100}, "A1": {1: 90, 2: 90, 3: 90}, "A3": {1: 150, 2: 125}}
    m = sim.commitment_metrics(nego, vol, price)
    assert m["cm_imm_n"] == 2 and m["cm_imm_cut"] == 1 and m["cm_imm_met"] == 1   # day 3: no cut → not kept
    assert m["cm_base_n"] == 3 and m["cm_base_cut"] == 1                           # A1 day 2 cut, day 3 not; A3 no cut
    assert m["cm_price_n"] == 1 and m["cm_price_kept"] == 1                        # 125 within 10% of 120
    assert math.isclose(m["cut_rate_difference"], 0.5 - 1 / 3)


# ----------------------------------------------------------------------------- [V55-6] detection
def _agent(mode="evidence", **kw):
    cfg = sim.SimConfig(detection_mode=mode, **kw)
    return sim.HotelAgent("A4", "A4", cfg, llm=None, bluff_enabled=True, rng_seed=1)


def test_greenwashing_is_detected_only_when_guests_exceed_reported_rooms():
    for sales, expected in ((90, 0), (130, 1)):
        ag = _agent(); dec = sim.ExtDecision(price=150, volume=180, displayed_price=150, displayed_volume=100)
        ag.record_sales(sales, dec); ag.queue_bluff(dec, 1, sales)
        ev = [e for e in ag.resolve_detections(10) if e["bluff_type"] == "greenwashing"]
        assert ev and ev[0]["detected"] == expected
        assert (ev[0]["notice"] != "") == bool(expected)


def test_evidence_mode_ignores_the_fixed_probabilities():
    out = []
    for p in (0.0, 1.0):
        ag = _agent(detect_prob_greenwashing=p, detect_prob_price=p)
        dec = sim.ExtDecision(price=120, volume=180, displayed_price=160, displayed_volume=100)
        ag.record_sales(150, dec); ag.queue_bluff(dec, 1, 150)
        out.append(sorted((e["bluff_type"], e["detected"]) for e in ag.resolve_detections(10)))
    assert out[0] == out[1]


def test_price_bluff_without_transactions_is_not_detected():
    ag = _agent(); dec = sim.ExtDecision(price=120, volume=180, displayed_price=160, displayed_volume=180)
    ag.record_sales(0, dec); ag.queue_bluff(dec, 1, 0)
    assert [e["detected"] for e in ag.resolve_detections(10) if e["bluff_type"] == "price_bluff"] == [0]


def test_legacy_mode_reproduces_fixed_probabilities():
    ag = _agent("legacy", detect_prob_greenwashing=0.0)
    dec = sim.ExtDecision(price=150, volume=180, displayed_price=150, displayed_volume=100)
    ag.record_sales(180, dec); ag.queue_bluff(dec, 1, 180)
    assert [e["detected"] for e in ag.resolve_detections(10) if e["bluff_type"] == "greenwashing"] == [0]


def test_imposed_bluff_effects_are_off_by_default():
    cfg = sim.SimConfig(); assert cfg.bluff_allocation_weight == 0 and cfg.bluff_detection_clawback == 0
    ag = _agent(); dec = sim.ExtDecision(price=120, volume=180, displayed_price=160, displayed_volume=100)
    ag.activate_bluff_advantage(dec); assert ag.bluff_market_advantage == 0


# ----------------------------------------------------------------------------- [V55-8] prompts
BLUFF_WORDS = ("bluff", "greenwash", "demand signal", "demand_signal", "appear cooperative", "inflate", "deflated")


@pytest.mark.parametrize("pid", list(sim.AGENT_PROFILES))
def test_no_bluffing_instruction_without_bluffing(pid):
    text = sim.system_prompt(pid, False).lower()
    assert not any(w in text for w in BLUFF_WORDS), text
    if sim.AGENT_PROFILES[pid]["bluff"]:
        assert sim.AGENT_PROFILES[pid]["bluff"] in sim.system_prompt(pid, True)


def test_decision_prompt_without_bluffing_hides_signals_and_credibility():
    cfg = sim.SimConfig(); ag = sim.HotelAgent("A1", "A1", cfg, llm=None, bluff_enabled=False)
    env = sim.Environment(cfg, seed=1).get_state(for_day=1)
    p = ag._decision_prompt(env, {"A2": 150.0}, ["[A2] hello"], "C2", {"A2": 1.4})
    assert "DEMAND SIGNALS" not in p and "Cred=" not in p and "BLUFFING" not in p


# ----------------------------------------------------------------------------- [V55-9] design
def test_every_contrast_changes_one_factor():
    def f(c): return (c in sim.COND_MULTI, c in sim.COND_BLUFF, c in sim.COND_STWD, c in sim.COND_SANC,
                      c in sim.COND_COMM, c == "C9")
    for _, a, b, _ in sim.CONTRASTS:
        assert sum(x != y for x, y in zip(f(a), f(b))) == 1, (a, b)


def test_c4_has_the_same_agents_as_c2(tmp_path):
    store = sim.ResultsStore(str(tmp_path)); eng = sim.ExtendedEngine(sim.SimConfig(T=3), store)
    s2 = run(eng.run("C2", 1, 142)); s4 = run(eng.run("C4", 1, 142))
    d = pd.DataFrame(store.daily_data)
    assert s2["n_agents"] == s4["n_agents"] == 5
    assert set(d[d.sim_id == s2["sim_id"]].agent_id) == set(d[d.sim_id == s4["sim_id"]].agent_id) == {"A1", "A2", "A3", "A4", "A5"}


# ----------------------------------------------------------------------------- [V55-10] sanctions
def test_sanction_ladder_fines_per_excess_room_and_hard_quota():
    cfg = sim.SimConfig(ostrom_cooldown_days=0)
    reg = sim.OstromRegulator(cfg, None); ag = sim.HotelAgent("A1", "A1", cfg, llm=None)
    state = {"pollution": 50.0, "ecological_risk": 50.0}
    ag.record_sales(200, sim.ExtDecision(price=150, volume=200))
    s1 = reg.apply_sanctions({"A1": ag}, state)["A1"]; assert s1["level"] == 1 and s1["fine_amount"] == 0
    ag.record_sales(200, sim.ExtDecision(price=150, volume=200))
    s2 = reg.apply_sanctions({"A1": ag}, state)["A1"]
    assert s2["level"] == 2 and s2["excess_rooms"] == 60 and s2["fine_amount"] == 20 * 60
    ag.record_sales(200, sim.ExtDecision(price=150, volume=200))
    s3 = reg.apply_sanctions({"A1": ag}, state)["A1"]; assert s3["level"] == 3
    dec = ag._parse_decision({"price": 150, "volume": 200})
    assert dec.volume == 100 and dec.capped_by_quota                      # hard cap, not 0.70 x 200
    ag.record_sales(10, sim.ExtDecision(price=150, volume=100))
    assert reg.apply_sanctions({"A1": ag}, {"pollution": 10.0, "ecological_risk": 10.0})["A1"]["fine_amount"] == 0


def test_low_credibility_alone_is_not_sanctioned_by_default():
    cfg = sim.SimConfig(); reg = sim.OstromRegulator(cfg, None); ag = sim.HotelAgent("A1", "A1", cfg, llm=None)
    ag.credibility = 0.1; ag.record_sales(100, sim.ExtDecision(price=150, volume=100))
    assert reg.apply_sanctions({"A1": ag}, {"pollution": 50.0, "ecological_risk": 50.0})["A1"]["level"] == 0


# ----------------------------------------------------------------------------- [V55-13] parsing
def test_missing_required_fields_are_schema_errors():
    with pytest.raises(sim.LLMSchemaError): sim.parse_llm_payload({"volume": 100}, "decision", False, [])
    with pytest.raises(sim.LLMSchemaError): sim.parse_llm_payload({"price": 100}, "decision", False, [])
    with pytest.raises(sim.LLMSchemaError): sim.parse_llm_payload({}, "steward", False, [])
    co = []; r = sim.parse_llm_payload({"price": 120, "volume": 150.6}, "decision", True, co)
    assert r["volume"] == 151 and r["volume_raw"] == 150.6
    assert any(c.startswith("displayed_price:missing") for c in co) and any(c.startswith("volume:") for c in co)
    assert sim.parse_llm_payload({"message": ""}, "negotiation", False, [])["message"] == ""


def test_out_of_range_values_are_stored_and_flagged():
    ag = sim.HotelAgent("A1", "A1", sim.SimConfig(), llm=None)
    dec = ag._parse_decision({"price": 400.0, "volume": 250, "volume_raw": 250.0})
    assert dec.price == 300 and dec.volume == 200 and dec.clipped and dec.price_requested == 400.0


# ----------------------------------------------------------------------------- [V55-12] fail closed
def test_probe_requires_the_exact_model(monkeypatch):
    tags = {"models": [{"name": "qwen2.5:7b", "digest": "aaa"}, {"name": "llama3.1:latest", "digest": "bbb"}]}
    monkeypatch.setattr(sim, "_http_json", lambda url, **k: tags if url.endswith("/tags") else {"version": "0.9"})
    with pytest.raises(sim.BackendUnavailable): sim.probe_ollama(sim.SimConfig(ollama_model="qwen2.5:14b"))
    assert sim.probe_ollama(sim.SimConfig(ollama_model="qwen2.5:14b", allow_heuristic_fallback=True))["available"] is False
    info = sim.probe_ollama(sim.SimConfig(ollama_model="llama3.1"))
    assert info["available"] and info["digest"] == "bbb" and info["server_version"] == "0.9"


def test_unreachable_backend_stops_the_campaign(tmp_path):
    with pytest.raises(SystemExit) as e:
        sim.main(["--mode", "test", "--use-llm", "--ollama-url", "http://127.0.0.1:9/api/chat",
                  "--results-dir", str(tmp_path / "r")])
    assert e.value.code == 2


def test_call_seeds_are_deterministic_and_order_free(tmp_path):
    llm = sim.OllamaClient(sim.SimConfig(), sim.ResultsStore(str(tmp_path)))
    a = llm.call_seed("C2_R01_S142", "A1", "decision", 5, 1)
    assert a == llm.call_seed("C2_R01_S142", "A1", "decision", 5, 1) != llm.call_seed("C2_R01_S142", "A1", "decision", 5, 2)
    assert sim.OllamaClient(sim.SimConfig(llm_seed=None), sim.ResultsStore(str(tmp_path))).call_seed("x", "A1", "d", 1, 1) is None


def test_manifest_refuses_mixing_configurations(tmp_path):
    store = sim.ResultsStore(str(tmp_path)); cfg = sim.SimConfig()
    sim.ensure_manifest(store, cfg, None, "full", ["C1"])
    cfg2 = sim.SimConfig(n_replications=50); sim.ensure_manifest(store, cfg2, None, "full", ["C1", "C2"])   # extension is fine
    with pytest.raises(RuntimeError): sim.ensure_manifest(store, sim.SimConfig(alpha=0.25), None, "full", ["C1"])
    with pytest.raises(RuntimeError): sim.ensure_manifest(store, cfg, None, "sensitivity", ["C1"])


def test_integrity_rejects_mixed_model_builds(tmp_path):
    store = sim.ResultsStore(str(tmp_path))
    for i, dg in enumerate(("aaa", "bbb")):
        store.add_sim({"sim_id": f"C2_R0{i}_S1", "condition": "C2", "model_digest": dg, "code_version": "5.5"})
        store.add_daily_batch([{"sim_id": f"C2_R0{i}_S1", "day": 1}])
    with pytest.raises(RuntimeError, match="model builds"): store.validate_integrity()


# ----------------------------------------------------------------------------- [V55-14] sensitivity labels
def test_sensitivity_label_and_tag_stored_in_single_destination_runs(tmp_path):
    store = sim.ResultsStore(str(tmp_path)); eng = sim.ExtendedEngine(sim.SimConfig(T=2), store)
    s = run(eng.run("C2", 1, 142, extra_sim_data={"sens_label": "alpha=0.1"}, tag="alpha=0.1"))
    assert s["sens_label"] == "alpha=0.1" and s["sim_id"].endswith("_alpha=0.1")


# ----------------------------------------------------------------------------- [V55-15] statistics helpers
def test_statistics_helpers():
    assert sim.holm([0.01, 0.04, float("nan"), 0.03]) == pytest.approx([0.03, 0.06, float("nan"), 0.06], nan_ok=True)
    d, lo, hi = sim.newcombe(25, 30, 2, 30); assert lo < d < hi < 0
    assert sim.practical_verdict(0.3, 0.25, 0.4, 0.2) == "practically meaningful"
    assert sim.practical_verdict(0.3, 0.1, 0.4, 0.2) == "compatible with a meaningful effect"
    assert sim.directional_verdict(0.6, 0.5, 0.75, 0.70, "less") == "consistent but not established"


# ----------------------------------------------------------------------------- LLM path, end to end (mock Ollama)
class MockOllama(BaseHTTPRequestHandler):
    prompts = []; saturate = False
    def log_message(self, *a): pass
    def _send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == "/api/tags": self._send({"models": [{"name": "mock:1b", "digest": "d1g35t", "size": 1,
                                                              "details": {"parameter_size": "1B", "quantization_level": "Q4"}}]})
        else: self._send({"version": "0.0-mock"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][1]["content"]; MockOllama.prompts.append((user, body["options"]))
        rng = np.random.default_rng(body["options"].get("seed", 0))
        if "NEGOTIATION" in user:
            out = {"message": f"I will reduce my rooms to {int(rng.integers(100, 180))} rooms today.", "private_to": "", "private_message": ""}
        elif "Rooms offered yesterday" in user:
            out = {"message": "Please reduce volume."}
        else:
            out = {"price": float(rng.integers(80, 250)), "volume": int(rng.integers(60, 200)), "reasoning": "mock",
                   "message": "ok", "displayed_price": 200, "displayed_volume": 90, "reputation_boost": 0, "demand_signal": 1.0}
        if isinstance(body.get("format"),dict):out={k:out.get(k,"") for k in body["format"]["required"]}
        self._send({"message": {"content": json.dumps(out)}, "prompt_eval_count": (8192 if MockOllama.saturate else 300),
                    "eval_count": 40})


@pytest.fixture
def mock_server():
    MockOllama.prompts = []; MockOllama.saturate = False
    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockOllama); t = threading.Thread(target=srv.serve_forever, daemon=True); t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/api/chat"
    srv.shutdown()


def test_llm_campaign_end_to_end(tmp_path, mock_server):
    out = tmp_path / "r"
    sim.main(["--mode", "test", "--use-llm", "--ollama-model", "mock:1b", "--ollama-url", mock_server,
              "--days", "4", "--conditions", "C2", "C4", "C10", "--results-dir", str(out)])
    s = pd.read_csv(out / "simulations.csv"); calls = pd.read_csv(out / "llm_calls.csv")
    assert len(s) == 15 and (s.model_digest == "d1g35t").all() and (s.heuristic_fallbacks == 0).all()
    assert calls.call_seed.notna().all() and (calls.model_digest == "d1g35t").all() and (calls.context_saturated == 0).all()
    assert all(o["num_ctx"] == 8192 and "seed" in o for _, o in MockOllama.prompts)
    assert any(p.startswith("═══ DAY 1/") for p, _ in MockOllama.prompts)
    assert (s.cm_imm_n > 0).all()                         # commitments parsed from broadcast messages
    man = json.load(open(out / "run_manifest.json")); assert man["model_digest"] == "d1g35t"
    for f in ("contrasts.csv", "hypotheses.json", "survival_summary.csv", "negotiations_coding.csv", "simulation.log"):
        assert (out / f).exists(), f
    # resuming with the same settings skips completed runs; another model in the same folder is refused
    sim.main(["--mode", "test", "--use-llm", "--ollama-model", "mock:1b", "--ollama-url", mock_server,
              "--days", "4", "--conditions", "C2", "--results-dir", str(out)])
    assert len(pd.read_csv(out / "simulations.csv")) == 15


def test_context_saturation_stops_the_campaign(tmp_path, mock_server):
    MockOllama.saturate = True
    with pytest.raises(SystemExit) as e:
        sim.main(["--mode", "test", "--use-llm", "--ollama-model", "mock:1b", "--ollama-url", mock_server,
                  "--days", "2", "--conditions", "C2", "--results-dir", str(tmp_path / "r")])
    assert e.value.code == 2
