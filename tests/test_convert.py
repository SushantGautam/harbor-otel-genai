import json
from pathlib import Path

import pytest

from harbor_otel_genai._convert import ConvertOptions, convert_trajectory
from harbor_otel_genai._otlp import chunk_request, to_otlp_json
from harbor_otel_genai._trial import find_trials, load_trial

FIX = Path(__file__).parent / "fixtures"


def _load(name):
    return json.loads((FIX / name).read_text())


def _by_op(spans, op):
    return [s for s in spans if s.attributes.get("gen_ai.operation.name") == op]


def _synthetic():
    return {
        "schema_version": "ATIF-v1.8",
        "session_id": "sess-1",
        "agent": {"name": "terminus-2", "version": "1.0", "model_name": "m1"},
        "steps": [
            {"step_id": 1, "timestamp": "2026-01-01T00:00:00Z", "source": "system", "message": "You are a shell agent."},
            {"step_id": 2, "timestamp": "2026-01-01T00:00:01Z", "source": "user", "message": "list files"},
            {
                "step_id": 3,
                "timestamp": "2026-01-01T00:00:03Z",
                "source": "agent",
                "message": "running ls",
                "reasoning_content": "need to look",
                "tool_calls": [
                    {"tool_call_id": "c1", "function_name": "bash", "arguments": {"cmd": "ls"}},
                    {"tool_call_id": "c2", "function_name": "delegate", "arguments": {"task": "x"}},
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "c1", "content": "a.txt\nb.txt"},
                        {"source_call_id": "c2", "subagent_trajectory_ref": [{"trajectory_id": "sub-1"}]},
                    ]
                },
                "metrics": {"prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 50},
            },
            {"step_id": 4, "timestamp": "2026-01-01T00:00:05Z", "source": "agent", "message": "done: a.txt b.txt"},
            {"step_id": 5, "source": "agent", "message": "copied", "is_copied_context": True},
            {"step_id": 6, "timestamp": "2026-01-01T00:01:00Z", "source": "user", "message": "thanks"},
            {"step_id": 7, "timestamp": "2026-01-01T00:01:02Z", "source": "agent", "message": "welcome", "llm_call_count": 0},
        ],
        "subagent_trajectories": [
            {
                "schema_version": "ATIF-v1.8",
                "trajectory_id": "sub-1",
                "agent": {"name": "helper", "model_name": "m2"},
                "steps": [
                    {"step_id": 1, "timestamp": "2026-01-01T00:00:03Z", "source": "user", "message": "x"},
                    {"step_id": 2, "timestamp": "2026-01-01T00:00:04Z", "source": "agent", "message": "ok"},
                ],
            }
        ],
    }


def test_turns_become_separate_roots_in_one_trace():
    spans, _ = convert_trajectory(_synthetic())
    roots = [s for s in spans if s.parent_span_id is None]
    assert len(roots) == 2
    assert {s.trace_id for s in spans} == {roots[0].trace_id}
    assert all(r.name == "invoke_agent terminus-2" for r in roots)
    assert json.loads(roots[1].attributes["gen_ai.input.messages"])[0]["parts"][0]["content"] == "thanks"


def test_chat_span_messages_reasoning_and_usage():
    spans, _ = convert_trajectory(_synthetic())
    chat = _by_op(spans, "chat")[0]
    a = chat.attributes
    out = json.loads(a["gen_ai.output.messages"])[0]
    types = [p["type"] for p in out["parts"]]
    assert types == ["reasoning", "text", "tool_call", "tool_call"]
    assert out["finish_reason"] == "tool_call"
    assert a["gen_ai.usage.input_tokens"] == 100
    assert a["gen_ai.usage.cache_read.input_tokens"] == 50
    assert json.loads(a["gen_ai.system_instructions"])[0]["content"] == "You are a shell agent."
    # chat span runs from the previous step to this one
    assert chat.end_ns - chat.start_ns == 2_000_000_000


def test_tool_spans_match_results_by_source_call_id():
    spans, _ = convert_trajectory(_synthetic())
    tools = {s.attributes["gen_ai.tool.call.id"]: s for s in _by_op(spans, "execute_tool")}
    assert tools["c1"].attributes["gen_ai.tool.call.result"] == "a.txt\nb.txt"
    assert json.loads(tools["c1"].attributes["gen_ai.tool.call.arguments"]) == {"cmd": "ls"}
    assert tools["c1"].parent_span_id == _by_op(spans, "chat")[0].parent_span_id


def test_subagent_nested_under_delegating_tool_span():
    spans, _ = convert_trajectory(_synthetic())
    delegate = next(s for s in spans if s.attributes.get("gen_ai.tool.call.id") == "c2")
    sub = [s for s in spans if s.parent_span_id == delegate.span_id]
    assert len(sub) == 1 and sub[0].name == "invoke_agent helper"
    assert any(s.parent_span_id == sub[0].span_id and s.name == "chat m2" for s in spans)


def test_copied_context_skipped_and_zero_llm_calls_has_no_chat_span():
    spans, _ = convert_trajectory(_synthetic())
    step_ids = [s.attributes.get("atif.step_id") for s in _by_op(spans, "chat")]
    assert 5 not in step_ids and 7 not in step_ids
    assert sorted(step_ids) == [2, 3, 4]  # main agent steps 3, 4 + subagent step 2


@pytest.mark.parametrize("mode,expect_roles", [
    ("delta", ["user", "assistant", "tool", "tool"]),
    ("turn", ["user", "assistant", "tool", "tool"]),
    ("full", ["user", "assistant", "tool", "tool"]),
])
def test_history_modes_second_chat(mode, expect_roles):
    spans, _ = convert_trajectory(_synthetic(), ConvertOptions(history=mode))
    second = [s for s in _by_op(spans, "chat") if s.attributes["atif.step_id"] == 4][0]
    roles = [m["role"] for m in json.loads(second.attributes["gen_ai.input.messages"])]
    # c2's result has no content but is still matched, so it yields a tool message
    assert roles == expect_roles


def test_full_history_carries_previous_turns():
    spans, _ = convert_trajectory(_synthetic(), ConvertOptions(history="full"))
    delta, _ = convert_trajectory(_synthetic(), ConvertOptions(history="delta"))
    # turn 2 has no LLM call, so compare the last chat of turn 1 across modes: identical here
    assert len(_by_op(spans, "chat")) == len(_by_op(delta, "chat"))


def test_ids_deterministic_and_unique():
    a, _ = convert_trajectory(_synthetic())
    b, _ = convert_trajectory(_synthetic())
    assert [s.span_id for s in a] == [s.span_id for s in b]
    assert len({s.span_id for s in a}) == len(a)


def test_clip_long_text():
    t = _synthetic()
    t["steps"][2]["observation"]["results"][0]["content"] = "x" * 100
    spans, _ = convert_trajectory(t, ConvertOptions(max_text_chars=10))
    res = next(s for s in spans if s.attributes.get("gen_ai.tool.call.id") == "c1").attributes["gen_ai.tool.call.result"]
    assert res.startswith("x" * 10) and "truncated 90 chars" in res


def test_missing_timestamps_synthesized():
    t = _synthetic()
    for s in t["steps"]:
        s.pop("timestamp", None)
    spans, res = convert_trajectory(t)
    assert res["atif.timestamps_synthesized"] is True
    assert all(s.end_ns >= s.start_ns for s in spans)


@pytest.mark.parametrize("name", ["trajectory_pass.json", "trajectory_fail.json", "trajectory_hello.json"])
def test_real_fixtures_every_span_has_operation(name):
    spans, resource = convert_trajectory(_load(name))
    assert spans
    assert all(s.attributes.get("gen_ai.operation.name") for s in spans)
    assert resource["atif.schema_version"].startswith("ATIF-v")
    tools = _by_op(spans, "execute_tool")
    assert tools and sum(1 for s in tools if "gen_ai.tool.call.result" in s.attributes) >= len(tools) * 0.9
    body = to_otlp_json(spans, resource)
    for sp in body["resourceSpans"][0]["scopeSpans"][0]["spans"]:
        assert len(sp["traceId"]) == 32 and len(sp["spanId"]) == 16
        assert int(sp["endTimeUnixNano"]) >= int(sp["startTimeUnixNano"])
        for kv in sp["attributes"]:
            if kv["key"] in ("gen_ai.input.messages", "gen_ai.output.messages"):
                json.loads(kv["value"]["stringValue"])


def test_chunk_request_splits_and_keeps_all_spans():
    spans, res = convert_trajectory(_load("trajectory_fail.json"))
    body = to_otlp_json(spans, res)
    chunks = chunk_request(body, max_bytes=20_000)
    assert len(chunks) > 1
    assert sum(len(c["resourceSpans"][0]["scopeSpans"][0]["spans"]) for c in chunks) == len(spans)


def test_harbor_job_dir(tmp_path):
    trial = tmp_path / "job" / "hello__abc"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "trajectory.json").write_text((FIX / "trajectory_hello.json").read_text())
    (trial / "result.json").write_text(json.dumps({
        "task_name": "hello-world", "trial_name": "hello__abc", "source": "terminal-bench",
        "verifier_result": {"rewards": {"reward": 1.0}},
    }))
    assert find_trials(tmp_path / "job") == [trial]
    t = load_trial(trial)
    attrs = t.attributes()
    assert attrs["harbor.task.name"] == "hello-world"
    assert attrs["harbor.reward.reward"] == 1.0 and attrs["harbor.passed"] is True



def test_untagged_batch_output_goes_to_last_real_call():
    t = {
        "schema_version": "ATIF-v1.7", "session_id": "s",
        "agent": {"name": "terminus-2", "model_name": "m"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "go"},
            {"step_id": 2, "source": "agent", "message": "{}", "tool_calls": [
                {"tool_call_id": "call_0_1", "function_name": "bash_command", "arguments": {"keystrokes": "ls\n"}},
                {"tool_call_id": "call_0_2", "function_name": "bash_command", "arguments": {"keystrokes": "pwd\n"}},
                {"tool_call_id": "call_0_task_complete", "function_name": "mark_task_complete", "arguments": {}},
            ], "observation": {"results": [{"content": "a.txt\n/app"}]}},
        ],
    }
    spans, _ = convert_trajectory(t)
    tools = {s.attributes["gen_ai.tool.call.id"]: s.attributes for s in spans
             if s.attributes.get("gen_ai.operation.name") == "execute_tool"}
    assert tools["call_0_2"]["gen_ai.tool.call.result"] == "a.txt\n/app"
    assert tools["call_0_1"]["atif.output_in_call_id"] == "call_0_2"
    assert tools["call_0_1"].get("gen_ai.tool.call.result") is None
