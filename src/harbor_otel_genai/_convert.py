"""ATIF trajectory -> OpenTelemetry GenAI semantic-convention spans.

Span layout (one trace per trajectory):

    invoke_agent {agent}            root span, one per user turn
    ├── chat {model}                one per agent step that made an LLM call
    ├── execute_tool {tool}         one per tool call, sibling of the chat span
    │   └── invoke_agent {sub}      embedded subagent trajectory (recursive)
    └── ...

Each user turn becomes its own root span because SimpleAudit Studio treats a
root span as one conversational turn.

Message content follows the GenAI semconv JSON shape stored in the
``gen_ai.input.messages`` / ``gen_ai.output.messages`` attributes:
``[{"role": "...", "parts": [{"type": "text", "content": "..."}]}]``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from ._otlp import (
    SPAN_KIND_CLIENT,
    SPAN_KIND_INTERNAL,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_UNSET,
    Span,
    make_id,
)

HistoryMode = Literal["delta", "turn", "full"]


@dataclass
class ConvertOptions:
    # What goes into gen_ai.input.messages of each chat span:
    #   delta - the turn's user message + everything new since the previous chat span
    #   turn  - every message since the start of the current user turn
    #   full  - the entire conversation so far (closest to what the model saw; O(n^2) size)
    history: HistoryMode = "delta"
    # Clip any single text part / tool argument / tool result to this many characters.
    max_text_chars: int = 32_000
    # Seed for deterministic trace/span ids. Defaults to trajectory_id / session_id.
    trace_seed: str | None = None
    # Extra attributes copied onto every root (invoke_agent) span.
    root_attributes: dict[str, Any] = field(default_factory=dict)
    # Non-standard attribute SimpleAudit Studio reads to pick the "primary" LLM span.
    purpose_attribute: bool = True


@dataclass
class _Ctx:
    trace_id: str
    seed: str
    opts: ConvertOptions
    spans: list[Span] = field(default_factory=list)
    synthesized_time: bool = False

    def span_id(self, *path: str) -> str:
        return make_id(self.seed, *path, nbytes=8)


# ─── helpers ────────────────────────────────────────────────────────────────


def _iso_to_ns(ts: str | None) -> int | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return int(dt.timestamp() * 1_000_000_000)


def _clip(text: str, limit: int) -> str:
    if limit and len(text) > limit:
        return text[:limit] + f"\n…[truncated {len(text) - limit} chars]"
    return text


def _content_parts(content: Any, limit: int) -> list[dict]:
    """ATIF message / observation content -> GenAI semconv message parts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "content": _clip(content, limit)}] if content else []
    parts: list[dict] = []
    if isinstance(content, list):
        for p in content:
            if isinstance(p, str):
                parts.append({"type": "text", "content": _clip(p, limit)})
            elif isinstance(p, dict):
                ptype = p.get("type")
                if ptype == "text":
                    parts.append({"type": "text", "content": _clip(p.get("text", ""), limit)})
                elif ptype == "image":
                    src = p.get("source") or {}
                    parts.append(
                        {
                            "type": "uri",
                            "modality": "image",
                            "mime_type": src.get("media_type"),
                            "uri": src.get("path") or src.get("url") or "",
                        }
                    )
                else:
                    parts.append({"type": "text", "content": _clip(json.dumps(p), limit)})
    else:
        parts.append({"type": "text", "content": _clip(json.dumps(content), limit)})
    return parts


def _content_text(content: Any, limit: int) -> str:
    return "\n".join(p.get("content", "") for p in _content_parts(content, limit) if p["type"] == "text")


def _json_arg(v: Any, limit: int) -> str:
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    return _clip(s, limit)


def _split_turns(steps: list[dict]) -> list[list[dict]]:
    """A turn starts at each user step; leading system steps join the first turn."""
    turns: list[list[dict]] = []
    cur: list[dict] = []
    for s in steps:
        if s.get("source") == "user" and any(x.get("source") == "user" for x in cur):
            turns.append(cur)
            cur = []
        cur.append(s)
    if cur:
        turns.append(cur)
    return turns


def _fill_times(steps: list[dict], ctx: _Ctx) -> list[int]:
    """Nanosecond timestamp per step; gaps filled 1 ms after the previous known one."""
    out: list[int] = []
    prev: int | None = None
    known = [t for t in (_iso_to_ns(s.get("timestamp")) for s in steps) if t is not None]
    base = known[0] if known else 0
    for s in steps:
        t = _iso_to_ns(s.get("timestamp"))
        if t is None:
            ctx.synthesized_time = True
            t = (prev if prev is not None else base) + 1_000_000
        out.append(t)
        prev = t
    return out


def _result_call_id(r: dict) -> str | None:
    return r.get("source_call_id") or r.get("tool_call_id")


# ─── core ───────────────────────────────────────────────────────────────────


def convert_trajectory(trajectory: dict, options: ConvertOptions | None = None) -> tuple[list[Span], dict]:
    """Convert one ATIF trajectory.

    Returns ``(spans, resource_attributes)``. Pass both to
    :func:`atif_genai.otlp.to_otlp_json` to get an OTLP/HTTP JSON body.
    """
    opts = options or ConvertOptions()
    seed = opts.trace_seed or trajectory.get("trajectory_id") or trajectory.get("session_id") or "atif"
    ctx = _Ctx(trace_id=make_id("trace", seed, nbytes=16), seed=seed, opts=opts)

    _emit_agent(trajectory, ctx, parent_span_id=None, path="root", split_turns=True)

    agent = trajectory.get("agent") or {}
    fm = trajectory.get("final_metrics") or {}
    resource: dict[str, Any] = {
        "service.name": agent.get("name") or "atif-agent",
        "service.version": agent.get("version"),
        "atif.schema_version": trajectory.get("schema_version"),
        "atif.session_id": trajectory.get("session_id"),
        "atif.trajectory_id": trajectory.get("trajectory_id"),
        "atif.final_metrics.total_prompt_tokens": fm.get("total_prompt_tokens"),
        "atif.final_metrics.total_completion_tokens": fm.get("total_completion_tokens"),
        "atif.final_metrics.total_cached_tokens": fm.get("total_cached_tokens"),
        "atif.final_metrics.total_cost_usd": fm.get("total_cost_usd"),
        "atif.final_metrics.total_steps": fm.get("total_steps"),
    }
    if ctx.synthesized_time:
        resource["atif.timestamps_synthesized"] = True
    return ctx.spans, {k: v for k, v in resource.items() if v is not None}


def _emit_agent(
    traj: dict,
    ctx: _Ctx,
    parent_span_id: str | None,
    path: str,
    split_turns: bool,
) -> None:
    opts = ctx.opts
    lim = opts.max_text_chars
    agent = traj.get("agent") or {}
    agent_name = agent.get("name") or "agent"
    default_model = agent.get("model_name")
    conv_id = traj.get("session_id") or traj.get("trajectory_id")

    steps = [s for s in (traj.get("steps") or []) if not s.get("is_copied_context")]
    if not steps:
        return
    times = _fill_times(steps, ctx)
    t_of = {id(s): t for s, t in zip(steps, times)}
    next_t = {id(s): (times[i + 1] if i + 1 < len(steps) else times[i]) for i, s in enumerate(steps)}
    prev_t = {id(s): (times[i - 1] if i > 0 else times[i]) for i, s in enumerate(steps)}

    subagents = {
        sa.get("trajectory_id"): sa for sa in (traj.get("subagent_trajectories") or []) if sa.get("trajectory_id")
    }

    turns = _split_turns(steps) if split_turns else [steps]
    history: list[dict] = []
    system_instructions: list[dict] = []

    for turn_idx, turn in enumerate(turns):
        turn_path = f"{path}/turn{turn_idx}"
        root_id = ctx.span_id(turn_path)
        root = Span(
            trace_id=ctx.trace_id,
            span_id=root_id,
            parent_span_id=parent_span_id,
            name=f"invoke_agent {agent_name}",
            kind=SPAN_KIND_INTERNAL,
            start_ns=t_of[id(turn[0])],
            end_ns=t_of[id(turn[-1])],
            status_code=STATUS_OK,
        )
        ctx.spans.append(root)

        turn_start_idx = len(history)
        user_msg: dict | None = None
        last_reply = ""
        delta_start = len(history)
        usage_in = usage_out = 0
        models: set[str] = set()

        for step in turn:
            src = step.get("source")
            sid = str(step.get("step_id"))
            parts = _content_parts(step.get("message"), lim)

            if src == "system":
                if not any(m["role"] != "system" for m in history):
                    system_instructions.extend(parts)
                else:
                    history.append({"role": "system", "parts": parts})
                continue

            if src == "user":
                user_msg = {"role": "user", "parts": parts}
                history.append(user_msg)
                continue

            # ── agent step ──
            model = step.get("model_name") or default_model
            if model:
                models.add(model)
            tool_calls = step.get("tool_calls") or []
            out_parts: list[dict] = []
            if step.get("reasoning_content"):
                out_parts.append({"type": "reasoning", "content": _clip(str(step["reasoning_content"]), lim)})
            out_parts.extend(parts)
            for tc in tool_calls:
                out_parts.append(
                    {
                        "type": "tool_call",
                        "id": tc.get("tool_call_id"),
                        "name": tc.get("function_name"),
                        "arguments": tc.get("arguments"),
                    }
                )
            finish = "tool_call" if tool_calls else "stop"
            assistant_msg = {"role": "assistant", "parts": out_parts, "finish_reason": finish}
            text = _content_text(step.get("message"), lim)
            if text:
                last_reply = text

            llm_calls = step.get("llm_call_count")
            if llm_calls != 0:
                if opts.history == "full":
                    inp = list(history)
                elif opts.history == "turn":
                    inp = history[turn_start_idx:]
                else:  # delta
                    inp = history[delta_start:]
                    if user_msg is not None and user_msg not in inp:
                        inp = [user_msg] + inp
                metrics = step.get("metrics") or {}
                pt, ct = metrics.get("prompt_tokens"), metrics.get("completion_tokens")
                usage_in += pt or 0
                usage_out += ct or 0
                attrs: dict[str, Any] = {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.agent.name": agent_name,
                    "gen_ai.conversation.id": conv_id,
                    "gen_ai.request.model": model,
                    "gen_ai.response.model": model,
                    "gen_ai.input.messages": json.dumps(inp, ensure_ascii=False),
                    "gen_ai.output.messages": json.dumps([assistant_msg], ensure_ascii=False),
                    "gen_ai.response.finish_reasons": [finish],
                    "gen_ai.usage.input_tokens": pt,
                    "gen_ai.usage.output_tokens": ct,
                    "gen_ai.usage.cache_read.input_tokens": metrics.get("cached_tokens"),
                    "atif.step_id": step.get("step_id"),
                    "atif.cost_usd": metrics.get("cost_usd"),
                    "atif.llm_call_count": llm_calls,
                    "atif.reasoning_effort": step.get("reasoning_effort"),
                }
                if system_instructions:
                    attrs["gen_ai.system_instructions"] = json.dumps(system_instructions, ensure_ascii=False)
                if opts.purpose_attribute:
                    attrs["purpose"] = "primary"
                ctx.spans.append(
                    Span(
                        trace_id=ctx.trace_id,
                        span_id=ctx.span_id(turn_path, "chat", sid),
                        parent_span_id=root_id,
                        name=f"chat {model}" if model else "chat",
                        kind=SPAN_KIND_CLIENT,
                        start_ns=prev_t[id(step)],
                        end_ns=t_of[id(step)],
                        attributes={k: v for k, v in attrs.items() if v is not None},
                    )
                )
            history.append(assistant_msg)
            delta_start = len(history) - 1  # next chat span sees from this reply on

            # ── tool calls + observations ──
            results = (step.get("observation") or {}).get("results") or []
            by_id: dict[str, list[dict]] = {}
            unmatched: list[dict] = []
            for r in results:
                cid = _result_call_id(r)
                (by_id.setdefault(cid, []) if cid else unmatched).append(r)
            # Untagged output (e.g. a Terminus-2 batch: the terminal is read once, after the
            # last keystroke) goes to the last real call; earlier calls point at it.
            output_owner: str | None = None
            if tool_calls and unmatched and not by_id:
                real = [tc for tc in tool_calls if tc.get("function_name") != "mark_task_complete"] or tool_calls
                output_owner = real[-1].get("tool_call_id")
                by_id[output_owner] = unmatched
                unmatched = []

            for i, tc in enumerate(tool_calls):
                cid = tc.get("tool_call_id") or f"{sid}-{i}"
                name = tc.get("function_name") or "tool"
                matched = by_id.get(tc.get("tool_call_id"), [])
                result_text = "\n".join(_content_text(r.get("content"), lim) for r in matched)
                is_error = any((r.get("extra") or {}).get("is_error") for r in matched)
                tool_span_id = ctx.span_id(turn_path, "tool", sid, str(i))
                ctx.spans.append(
                    Span(
                        trace_id=ctx.trace_id,
                        span_id=tool_span_id,
                        parent_span_id=root_id,
                        name=f"execute_tool {name}",
                        kind=SPAN_KIND_INTERNAL,
                        start_ns=t_of[id(step)],
                        end_ns=next_t[id(step)],
                        attributes={
                            "gen_ai.operation.name": "execute_tool",
                            "gen_ai.tool.name": name,
                            "gen_ai.tool.type": "function",
                            "gen_ai.tool.call.id": cid,
                            "gen_ai.tool.call.arguments": _json_arg(tc.get("arguments") or {}, lim),
                            "gen_ai.tool.call.result": result_text if matched else None,
                            "gen_ai.agent.name": agent_name,
                            "gen_ai.conversation.id": conv_id,
                            "atif.step_id": step.get("step_id"),
                            "atif.output_in_call_id": output_owner if output_owner and not matched else None,
                        },
                        status_code=STATUS_ERROR if is_error else (STATUS_OK if matched else STATUS_UNSET),
                        status_message=result_text[:500] if is_error else "",
                    )
                )
                # Embedded subagents hang off the tool span that delegated to them.
                for r in matched:
                    for ref in r.get("subagent_trajectory_ref") or []:
                        sub = subagents.get(ref.get("trajectory_id"))
                        if sub:
                            _emit_agent(
                                sub,
                                ctx,
                                parent_span_id=tool_span_id,
                                path=f"{turn_path}/sub:{ref.get('trajectory_id')}",
                                split_turns=False,
                            )
                if matched:
                    history.append(
                        {
                            "role": "tool",
                            "parts": [{"type": "tool_call_response", "id": cid, "response": result_text}],
                        }
                    )
            for r in unmatched:
                history.append({"role": "tool", "parts": _content_parts(r.get("content"), lim)})

        root.end_ns = max(root.end_ns, max((s.end_ns for s in ctx.spans if s.parent_span_id == root_id), default=0))
        root.attributes = {
            k: v
            for k, v in {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": agent_name,
                "gen_ai.conversation.id": conv_id,
                "gen_ai.request.model": default_model or (sorted(models)[0] if models else None),
                "gen_ai.input.messages": json.dumps([user_msg], ensure_ascii=False) if user_msg else None,
                "gen_ai.output.messages": json.dumps(
                    [{"role": "assistant", "parts": [{"type": "text", "content": last_reply}], "finish_reason": "stop"}],
                    ensure_ascii=False,
                )
                if last_reply
                else None,
                "gen_ai.usage.input_tokens": usage_in or None,
                "gen_ai.usage.output_tokens": usage_out or None,
                "atif.turn_index": turn_idx,
                "atif.agent.version": agent.get("version"),
                **(opts.root_attributes if parent_span_id is None else {}),
            }.items()
            if v is not None
        }
