"""Plugin end-to-end against a real OTLP/HTTP receiver (SimpleAudit's EphemeralOTLPReceiver)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("simpleaudit.tracing.otlp")
pytest.importorskip("aiohttp")

from simpleaudit.tracing.auth import OTLPAuth  # noqa: E402
from simpleaudit.tracing.otlp import EphemeralOTLPReceiver  # noqa: E402

from harbor_otel_genai import OtelGenAIPlugin, build_request  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


def _trial(tmp_path, fixture="trajectory_hello.json", reward=1.0):
    trial = tmp_path / "job" / "hello__abc"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "trajectory.json").write_text((FIX / fixture).read_text())
    (trial / "result.json").write_text(json.dumps({
        "task_name": "hello-world", "trial_name": "hello__abc", "verifier_result": {"rewards": {"reward": reward}},
    }))
    return trial


async def test_trial_end_hook_pushes_to_simpleaudit(tmp_path):
    trial = _trial(tmp_path, "trajectory_fail.json", reward=0.0)
    with EphemeralOTLPReceiver() as rx:
        plugin = OtelGenAIPlugin(endpoint=rx.endpoint, run="nightly")
        hooks = []
        await plugin.on_job_start(SimpleNamespace(job_dir=trial.parent, on_trial_ended=hooks.append))
        await hooks[0](SimpleNamespace(config=SimpleNamespace(trial_name=trial.name), result=None))

        expected = build_request(trial)["resourceSpans"][0]["scopeSpans"][0]["spans"]
        stored = rx.store.all()
        assert plugin.stats == {"pushed": 1, "skipped": 0, "failed": 0}
        assert len(stored) == len(expected) > 50
        root = next(s for s in stored if not s.get("parent_span_id"))
        assert root["attributes"]["harbor.task.name"] == "hello-world"
        assert root["attributes"]["harbor.passed"] is False
        assert root["attributes"]["run"] == "nightly"
        ids = {s["span_id"] for s in stored}
        assert all(s["parent_span_id"] in ids for s in stored if s.get("parent_span_id"))
        tool = next(s for s in stored if s["attributes"].get("gen_ai.operation.name") == "execute_tool")
        assert tool["attributes"]["gen_ai.tool.name"] and "gen_ai.tool.call.arguments" in tool["attributes"]


def test_token_auth(tmp_path):
    trial = _trial(tmp_path)
    auth = OTLPAuth("bearer")
    auth.add_bearer("sa_otlp_test_token", target_id="terminal-bench")
    with EphemeralOTLPReceiver(auth=auth) as rx:
        assert not OtelGenAIPlugin(endpoint=rx.endpoint, token="wrong").push_trial(trial)
        assert len(rx.store) == 0
        assert OtelGenAIPlugin(endpoint=rx.endpoint, token="sa_otlp_test_token").push_trial(trial)
        assert len(rx.store) > 0


def test_trial_without_trajectory_is_skipped(tmp_path):
    (tmp_path / "t1").mkdir()
    p = OtelGenAIPlugin(endpoint="http://127.0.0.1:9/v1/traces")
    assert not p.push_trial(tmp_path / "t1")
    assert p.stats["skipped"] == 1


async def test_missing_endpoint_fails_fast(monkeypatch):
    for v in ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(v, raising=False)
    with pytest.raises(RuntimeError, match="endpoint"):
        await OtelGenAIPlugin().on_job_start(SimpleNamespace(job_dir="x", on_trial_ended=lambda cb: None))


def test_registered_with_harbor():
    from harbor.cli.plugin_registry import resolve_plugin_import_path

    assert resolve_plugin_import_path("otel-genai") == "harbor_otel_genai.plugin:OtelGenAIPlugin"


def test_basic_auth(tmp_path):
    trial = _trial(tmp_path)
    auth = OTLPAuth("basic")
    auth.add_basic("harbor", "s3cret", target_id="terminal-bench")
    with EphemeralOTLPReceiver(auth=auth) as rx:
        assert not OtelGenAIPlugin(endpoint=rx.endpoint, basic="harbor:wrong").push_trial(trial)
        assert len(rx.store) == 0
        assert OtelGenAIPlugin(endpoint=rx.endpoint, basic="harbor:s3cret").push_trial(trial)
        assert len(rx.store) > 0


def test_standard_otel_env_vars(tmp_path, monkeypatch):
    trial = _trial(tmp_path)
    auth = OTLPAuth("bearer")
    auth.add_bearer("env token", target_id="terminal-bench")
    with EphemeralOTLPReceiver(auth=auth) as rx:
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", rx.base_url)  # base URL: /v1/traces appended
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer%20env%20token")  # URL-encoded
        plugin = OtelGenAIPlugin()
        assert plugin._endpoint == rx.endpoint
        assert plugin.push_trial(trial)
        assert len(rx.store) > 0
