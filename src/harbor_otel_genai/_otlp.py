"""Minimal span model and OTLP/HTTP-JSON encoding (no opentelemetry dependency)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

SPAN_KIND_INTERNAL = 1
SPAN_KIND_CLIENT = 3

STATUS_UNSET = 0
STATUS_OK = 1
STATUS_ERROR = 2


@dataclass
class Span:
    trace_id: str
    span_id: str
    name: str
    start_ns: int
    end_ns: int
    parent_span_id: str | None = None
    kind: int = SPAN_KIND_INTERNAL
    attributes: dict[str, Any] = field(default_factory=dict)
    status_code: int = STATUS_UNSET
    status_message: str = ""


def make_id(*parts: str, nbytes: int) -> str:
    """Deterministic hex id from arbitrary string parts."""
    h = hashlib.sha256("\x1f".join(parts).encode()).hexdigest()
    out = h[: nbytes * 2]
    # All-zero ids are invalid in OTLP.
    return out if int(out, 16) else "1".rjust(nbytes * 2, "0")


def _any_value(v: Any) -> dict:
    if isinstance(v, bool):
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, (list, tuple)):
        return {"arrayValue": {"values": [_any_value(x) for x in v]}}
    if isinstance(v, dict):
        return {"kvlistValue": {"values": _attrs(v)}}
    return {"stringValue": "" if v is None else str(v)}


def _attrs(d: dict[str, Any]) -> list[dict]:
    return [{"key": k, "value": _any_value(v)} for k, v in d.items() if v is not None]


def span_to_json(s: Span) -> dict:
    out: dict[str, Any] = {
        "traceId": s.trace_id,
        "spanId": s.span_id,
        "name": s.name,
        "kind": s.kind,
        "startTimeUnixNano": str(s.start_ns),
        "endTimeUnixNano": str(max(s.end_ns, s.start_ns)),
        "attributes": _attrs(s.attributes),
    }
    if s.parent_span_id:
        out["parentSpanId"] = s.parent_span_id
    if s.status_code:
        out["status"] = {"code": s.status_code}
        if s.status_message:
            out["status"]["message"] = s.status_message
    return out


def to_otlp_json(
    spans: Iterable[Span],
    resource: dict[str, Any] | None = None,
    scope_name: str = "harbor-otel-genai",
    scope_version: str = "0.1.0",
) -> dict:
    """Wrap spans in a single ExportTraceServiceRequest (OTLP/HTTP JSON)."""
    return {
        "resourceSpans": [
            {
                "resource": {"attributes": _attrs(resource or {})},
                "scopeSpans": [
                    {
                        "scope": {"name": scope_name, "version": scope_version},
                        "spans": [span_to_json(s) for s in spans],
                    }
                ],
            }
        ]
    }


def chunk_request(request: dict, max_bytes: int = 4_000_000) -> list[dict]:
    """Split one request into several so each encoded body stays under max_bytes.

    Spans are kept whole; a single oversized span still goes out alone.
    """
    out: list[dict] = []
    for rs in request["resourceSpans"]:
        for ss in rs["scopeSpans"]:
            batch: list[dict] = []
            size = 0
            for span in ss["spans"]:
                n = len(json.dumps(span))
                if batch and size + n > max_bytes:
                    out.append(_wrap(rs, ss, batch))
                    batch, size = [], 0
                batch.append(span)
                size += n
            if batch:
                out.append(_wrap(rs, ss, batch))
    return out


def _wrap(rs: dict, ss: dict, spans: list[dict]) -> dict:
    return {
        "resourceSpans": [
            {
                "resource": rs.get("resource", {}),
                "scopeSpans": [{"scope": ss.get("scope", {}), "spans": spans}],
            }
        ]
    }
