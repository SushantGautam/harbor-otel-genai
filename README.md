# harbor-otel-genai

A [Harbor](https://github.com/harbor-framework/harbor) job plugin that pushes every finished trial, for example a Terminal-Bench 2.0 task, to any OTLP/HTTP endpoint as OpenTelemetry **GenAI semantic-convention** spans. Examples: [SimpleAudit](https://github.com/SimulaMet/simpleaudit), an OTel Collector, or Langfuse.

```bash
pip install harbor-otel-genai

harbor run -d terminal-bench@2.0 -a claude-code -m anthropic/claude-sonnet-5-5 \
  --plugin otel-genai \
  --pk endpoint=http://127.0.0.1:4318/v1/traces
```

Harbor's built-in `atif2otel` plugin emits OpenInference attributes (`openinference.span.kind`, `llm.*`). This plugin emits `gen_ai.*` instead, for backends that follow the OTel GenAI conventions. See [harbor#4352](https://github.com/harbor-framework/harbor/issues/4352).

When a trial ends, the plugin:

1. reads the trial's ATIF trajectory (`<trial>/agent/trajectory.json`), which Harbor writes for Terminus-2, Claude Code, Codex, OpenHands, Gemini CLI and other ATIF agents;
2. converts it to GenAI spans: `invoke_agent` per user turn, `chat` per LLM call, and `execute_tool` per tool call;
3. stamps the root span with `harbor.task.name`, `harbor.trial.name`, `harbor.reward.<name>` and `harbor.passed`, plus any extra `--pk key=value`;
4. POSTs gzipped OTLP/JSON to the endpoint. Requests are chunked to stay under 4 MB.

Trials from agents that do not write ATIF are skipped and logged. A failed push is logged and never fails the Harbor job.

## Options

| `--pk` key | Env fallback | Meaning |
|---|---|---|
| `endpoint` | `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, or `OTEL_EXPORTER_OTLP_ENDPOINT` + `/v1/traces` | OTLP/HTTP traces URL (required) |
| `token` | | Bearer token, sent as `Authorization: Bearer …` |
| `basic` | | `user:pass` for Basic auth |
| | `OTEL_EXPORTER_OTLP_TRACES_HEADERS` / `OTEL_EXPORTER_OTLP_HEADERS` | Any headers, as `k=v,k2=v2` (URL-encoded) |
| `history` | | What each chat span's `gen_ai.input.messages` holds: `delta` (default), `turn` or `full` |
| `max_text_chars` | | Clip long messages and tool output (default `32000`; `0` means never) |
| anything else | | Copied onto the root span, e.g. `run=nightly` |

Prefer the env vars for secrets. Harbor does not persist plugin options, but `--pk token=…` ends up in your shell history.

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Bearer%20<token>"
harbor run ... --plugin otel-genai
```

### SimpleAudit

- **SimpleAudit's receiver**: `simpleaudit.tracing.otlp.EphemeralOTLPReceiver` / `SharedOTLPReceiver` (`pip install 'simpleaudit[tracing]'`). Use its `.endpoint`. Bearer and Basic auth both work with `OTLPAuth`.
- **SimpleAudit Studio**: `http://<studio>/otlp/v1/traces` with an `sa_otlp_` token. Studio keeps a trace only once an audit run claims its trace id.

## Span mapping

| ATIF | GenAI semconv |
|---|---|
| trajectory / user turn | `invoke_agent {agent}` root span, `gen_ai.agent.name`, `gen_ai.conversation.id` |
| agent step | `chat {model}`: `gen_ai.input.messages` / `gen_ai.output.messages` (role/parts JSON), `gen_ai.usage.*` |
| `reasoning_content` | `reasoning` part in the output messages |
| `tool_calls[]` + observation (matched by `source_call_id`) | `execute_tool {name}`: `gen_ai.tool.call.id` / `arguments` / `result` |
| untagged batch output (Terminus-2) | `result` on the batch's last call; earlier calls get `atif.output_in_call_id` |
| subagent trajectories | nested `invoke_agent` under the delegating tool span |

ATIF records one timestamp per step, so span timings are derived from the gaps between steps.

## Development

```bash
uv pip install -e '.[dev]' && pytest
```

The tests push into a real OTLP receiver, SimpleAudit's `EphemeralOTLPReceiver`, with bearer, Basic and env-var auth. The fixtures are ATIF trajectories from the Harbor repo (Apache-2.0).

## Examples

- `examples/simpleaudit_judge.py`: judge each trial twice with SimpleAudit, once on the task and final reply
  and once with trace evidence. It uses SimpleAudit's trace-evidence judging, which is not in a SimpleAudit
  release yet. The study that uses it: https://github.com/SushantGautam/simpleaudit-tbench
- `examples/hack_check.py`: compare judge verdicts with hack-verifiable Terminal-Bench ground truth.
