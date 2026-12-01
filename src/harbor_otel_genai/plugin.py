"""Harbor job plugin: push every finished trial to any OTLP/HTTP endpoint as GenAI spans.

    harbor run -d terminal-bench@2.0 -a claude-code -m ... \\
        --plugin otel-genai \\
        --pk endpoint=http://127.0.0.1:4318/v1/traces \\
        --pk token=...                  # optional bearer token

Endpoint and headers fall back to the standard OTel exporter env vars
(``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` / ``OTEL_EXPORTER_OTLP_ENDPOINT``,
``OTEL_EXPORTER_OTLP_TRACES_HEADERS`` / ``OTEL_EXPORTER_OTLP_HEADERS``).

When a trial ends, its ATIF trajectory (``<trial>/agent/trajectory.json``) is
converted to OpenTelemetry GenAI-semconv spans, stamped with the Harbor task,
reward and pass/fail, and POSTed as OTLP/HTTP JSON. Any other ``--pk key=value``
is added to the root span (e.g. ``--pk run=nightly``).
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any

from harbor.models.job.plugin import BaseJobPlugin

from ._convert import ConvertOptions, convert_trajectory
from ._otlp import to_otlp_json
from ._push import auth_headers, env_endpoint, env_headers, push_request
from ._trial import Trial, load_trial

logger = logging.getLogger(__name__)


def build_request(trial_dir: Path, result: dict | None = None, extra: dict[str, Any] | None = None,
                  history: str = "delta", max_text_chars: int = 32_000) -> dict | None:
    """OTLP/JSON request for one Harbor trial dir, or None if it has no ATIF trajectory."""
    trial = load_trial(Path(trial_dir))
    if trial is None:
        return None
    if result is not None:
        trial = Trial(path=trial.path, trajectory=trial.trajectory, result=result)
    attrs = {**trial.attributes(), **(extra or {})}
    spans, resource = convert_trajectory(
        trial.trajectory,
        ConvertOptions(history=history, max_text_chars=max_text_chars,
                       trace_seed=attrs.get("harbor.trial.name"), root_attributes=attrs),
    )
    return to_otlp_json(spans, resource) if spans else None


class OtelGenAIPlugin(BaseJobPlugin):
    def __init__(
        self,
        *,
        endpoint: str | None = None,
        token: str | None = None,
        basic: str | None = None,
        history: str = "delta",
        max_text_chars: int | str = 32_000,
        **extra: Any,
    ):
        super().__init__()
        self._endpoint = endpoint or env_endpoint()
        # Explicit token/basic win over headers from the OTel env vars.
        self._headers = {**env_headers(), **auth_headers(token, basic)}
        self._history = history
        self._max_text_chars = int(max_text_chars)
        self._extra = {k: v for k, v in extra.items() if v is not None}
        self._job_dir: Path | None = None
        self.stats = {"pushed": 0, "skipped": 0, "failed": 0}

    async def on_job_start(self, job) -> None:
        if not self._endpoint:
            raise RuntimeError("otel-genai plugin needs --pk endpoint=http://<host>:<port>/v1/traces "
                               "(or env OTEL_EXPORTER_OTLP_TRACES_ENDPOINT / OTEL_EXPORTER_OTLP_ENDPOINT)")
        self._job_dir = Path(job.job_dir)
        job.on_trial_ended(self._on_trial_ended)

    async def _on_trial_ended(self, event) -> None:
        if self._job_dir is None:
            return
        try:
            result = event.result.model_dump(mode="json") if getattr(event, "result", None) is not None else None
        except Exception:
            result = None
        try:
            await asyncio.to_thread(self.push_trial, self._job_dir / event.config.trial_name, result)
        except Exception:
            self.stats["failed"] += 1
            logger.warning("otel-genai plugin: push failed for %s", event.config.trial_name, exc_info=True)

    def push_trial(self, trial_dir: Path, result: dict | None = None) -> bool:
        req = build_request(trial_dir, result, self._extra, self._history, self._max_text_chars)
        if req is None:
            self.stats["skipped"] += 1
            logger.info("otel-genai plugin: %s has no agent/trajectory.json (agent without ATIF support)",
                        Path(trial_dir).name)
            return False
        res = push_request(req, self._endpoint, self._headers)
        if not res.ok:
            self.stats["failed"] += 1
            logger.warning("otel-genai plugin: %s: sent %d, rejected %d, %s",
                           Path(trial_dir).name, res.sent, res.rejected, res.errors)
            return False
        self.stats["pushed"] += 1
        return True

    async def on_job_end(self, job_result) -> None:
        logger.info("otel-genai plugin: %s", self.stats)
