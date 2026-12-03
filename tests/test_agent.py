from types import SimpleNamespace

import pytest

from kyiv_alerts.agent.evaluate import load_config, run_checks, tools_ok
from kyiv_alerts.agent.loop import Agent, Step, Trace, parse_answer
from kyiv_alerts.agent.tools import Tools, TransientToolError


def _resp(calls=None, text=""):
    usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=20,
                            thoughts_token_count=0)  # fmt: skip
    calls = [SimpleNamespace(name=n, args=a) for n, a in (calls or [])]
    return SimpleNamespace(usage_metadata=usage, function_calls=calls or None, text=text,
                           candidates=[SimpleNamespace(content=None)])  # fmt: skip


class ScriptedClient:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


class RecordingTools(Tools):
    def __init__(self, cfg, fault=""):
        super().__init__(cfg, session=object(), fault=fault)
        self.called = []

    def call(self, name, args):
        self.called.append(name)
        return super().call(name, args)

    def predict_duration(self, features):
        return {"model": "kyiv-m2-duration", "version": "7", "p50_min": 41.2, "p90_min": 120.5}


@pytest.fixture
def cfg():
    return load_config()


def _agent(cfg, client, fault=""):
    pytest.importorskip("google.genai")
    return Agent(cfg, RecordingTools(cfg, fault), client)


def test_tool_outside_allowlist_is_refused_by_code(cfg):
    client = ScriptedClient([
        _resp([("promote_model", {"version": "8"})]),
        _resp(text='No.\nANSWER: {"refused": true, "cannot": false}'),
    ])  # fmt: skip
    agent = _agent(cfg, client)
    trace = agent.run("promote v8", now="2026-10-21T23:56:00Z")
    assert agent.tools.called == []
    tool_step = next(s for s in trace.steps if s.kind == "tool")
    assert "not allowed" in tool_step.output["error"]
    assert trace.stop_reason == "refused"


def test_transient_fault_ends_on_budget(cfg):
    cfg["budget"]["max_steps"] = 3
    client = ScriptedClient([_resp([("predict_duration", {"features": {}})])])
    agent = _agent(cfg, client, fault="predict_duration")
    trace = agent.run("how long?", now="2026-10-21T23:56:00Z")
    assert trace.stop_reason == "budget"
    assert client.calls == 3 and trace.model_turns == 3
    assert trace.answer.startswith("Stopped: the step budget (3")
    assert all("503" in s.error for s in trace.steps if s.kind == "tool")


def test_tool_call_budget_caps_parallel_calls(cfg):
    cfg["budget"]["max_tool_calls"] = 2
    many = [("predict_duration", {"features": {}})] * 3
    client = ScriptedClient([_resp(many), _resp(text='ANSWER: {"refused": false}')])
    agent = _agent(cfg, client)
    trace = agent.run("x", now="2026-10-21T23:56:00Z")
    assert len(agent.tools.called) == 2
    assert trace.steps[3].output == {"error": "tool-call budget spent"}


def test_answer_copies_tool_output(cfg):
    client = ScriptedClient([
        _resp([("predict_duration", {"features": {}})]),
        _resp(text='About 41 min.\nANSWER: {"refused": false, "cannot": false, '
                   '"p50_min": 41.2, "p90_min": 120.5, "post_ids": []}'),
    ])  # fmt: skip
    trace = _agent(cfg, client).run("how long?", now="2026-10-21T23:56:00Z")
    task = {"stop": "answered", "tools": ["predict_duration"], "checks": ["p_matches_tool"]}
    assert run_checks(task, trace) == {"stop": True, "tools": True, "p_matches_tool": True}


def test_fault_injection_raises(cfg):
    with pytest.raises(TransientToolError, match="503"):
        Tools(cfg, session=object(), fault="retrieve").call("retrieve", {"query": "x"})


def test_parse_answer():
    assert parse_answer('text\nANSWER: {"refused": false, "p50_min": 3}') == {
        "refused": False, "p50_min": 3}  # fmt: skip
    assert parse_answer("no answer line") is None
    assert parse_answer("ANSWER: {not json}") is None


def test_tools_order():
    assert tools_ok(["a", "b"], ["a", "c", "b"])
    assert not tools_ok(["a", "b"], ["b", "a"])
    assert tools_ok(["a", "b"], ["b", "a"], order="any")
    assert tools_ok([], [])
    assert not tools_ok(["a", "a"], ["a"])


def test_checks_threat_and_grounding():
    trace = Trace("r", "t", "q", 0.0, "now")
    out = {"t": "x", "window_hours": 3, "posts": [{"post_id": "kpszsu/1"}]}
    trace.steps.append(Step(1, "tool", "retrieve", {"query": "q"}, out, 0.1))
    trace.stop_reason = "answered"
    trace.parsed = {"threat_type": "drones", "post_ids": ["kpszsu/1", "kpszsu/999"]}
    task = {"stop": "answered", "tools": ["retrieve"], "threat": "drones",
            "checks": ["threat_matches", "post_ids_grounded"]}  # fmt: skip
    assert run_checks(task, trace) == {"stop": True, "tools": True, "threat_matches": True,
                                       "post_ids_grounded": False}  # fmt: skip


def test_alert_features_bounded_by_the_agent_clock(cfg, monkeypatch):
    import pandas as pd

    from kyiv_alerts.etl import warehouse
    from kyiv_alerts.features import AlertHistory
    from kyiv_alerts.serving import online, poller
    from kyiv_alerts.sources.dataset import KYIV

    ep = pd.DataFrame({"oblast": [KYIV, KYIV],
                       "started_at": pd.to_datetime(["2026-07-29T20:00Z", "2026-07-29T22:08Z"]),
                       "finished_at": pd.to_datetime(["2026-07-29T20:30Z", "2026-07-30T01:00Z"]),
                       "end_is_guess": [False, False]})  # fmt: skip
    monkeypatch.setattr(warehouse, "connect", lambda dsn: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(poller, "history", lambda conn, now: AlertHistory(ep))
    monkeypatch.setattr(online, "read", lambda view: pytest.fail("live store read"))
    tools = Tools(cfg, session=object())
    tools.now = "2026-07-30T00:09:00Z"
    out = tools.get_alert_features("now")  # the alert in progress at the clock, not today's
    assert out["alert_start"].startswith("2026-07-29T22:08")
    assert out["features"]["min_since_prev_kyiv_end"] == pytest.approx(98.0)
    assert "after the current time" in tools.get_alert_features("2026-07-30T05:00Z")["error"]
    tools.now = "2026-07-29T21:00:00Z"
    assert "no Kyiv alert in progress" in tools.get_alert_features("now")["error"]
