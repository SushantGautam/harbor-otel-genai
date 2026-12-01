"""POST OTLP/HTTP-JSON requests (stdlib only)."""

from __future__ import annotations

import base64
import gzip
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

from ._otlp import chunk_request


@dataclass
class PushResult:
    sent: int = 0
    rejected: int = 0
    errors: list[str] | None = None

    @property
    def ok(self) -> bool:
        return not self.rejected and not self.errors


def auth_headers(token: str | None = None, basic: str | None = None) -> dict[str, str]:
    if basic:
        return {"Authorization": "Basic " + base64.b64encode(basic.encode()).decode()}
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def push_request(
    request: dict,
    endpoint: str,
    headers: dict[str, str] | None = None,
    max_request_bytes: int = 4_000_000,
    timeout: float = 60,
) -> PushResult:
    """Send one ExportTraceServiceRequest, split into chunks under max_request_bytes.

    Never raises for HTTP/transport errors; they are collected in ``errors``.
    Note: some receivers (SimpleAudit Studio) answer 200 even when they reject
    spans, so ``partialSuccess.rejectedSpans`` is checked too.
    """
    res = PushResult(errors=[])
    hdrs = {"Content-Type": "application/json", "Content-Encoding": "gzip", **(headers or {})}
    for body in chunk_request(request, max_bytes=max_request_bytes):
        n = len(body["resourceSpans"][0]["scopeSpans"][0]["spans"])
        data = gzip.compress(json.dumps(body, ensure_ascii=False).encode())
        req = urllib.request.Request(endpoint, data=data, headers=hdrs, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode() or "{}"
        except urllib.error.HTTPError as e:
            res.errors.append(f"HTTP {e.code}: {e.read()[:300]!r}")
            continue
        except (urllib.error.URLError, OSError) as e:
            res.errors.append(f"{type(e).__name__}: {getattr(e, 'reason', e)}")
            continue
        try:
            ps = (json.loads(text) or {}).get("partialSuccess") or {}
        except json.JSONDecodeError:
            ps = {}
        rejected = int(ps.get("rejectedSpans") or 0)
        res.sent += n - rejected
        res.rejected += rejected
        if rejected and ps.get("errorMessage"):
            res.errors.append(f"rejected {rejected}: {ps['errorMessage']}")
    return res


def env_endpoint() -> str | None:
    """Traces URL from the standard OTel exporter env vars."""
    url = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    if url:
        return url
    base = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    return base.rstrip("/") + "/v1/traces" if base else None


def env_headers() -> dict[str, str]:
    """Headers from OTEL_EXPORTER_OTLP_TRACES_HEADERS / OTEL_EXPORTER_OTLP_HEADERS ("k=v,k2=v2", URL-encoded)."""
    raw = os.getenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS") or os.getenv("OTEL_EXPORTER_OTLP_HEADERS") or ""
    out: dict[str, str] = {}
    for item in raw.split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            out[urllib.parse.unquote(k.strip())] = urllib.parse.unquote(v.strip())
    return out
