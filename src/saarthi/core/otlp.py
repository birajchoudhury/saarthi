"""OTLP/JSON encoding and decoding, by hand (no OpenTelemetry library).

Follows the OTLP specification's JSON encoding:
  - field names in lowerCamelCase; traceId / spanId as hex strings
  - enums as integers (span kind, status code)
  - 64-bit integers (timestamps, intValue) as decimal strings; numbers accepted when decoding
  - unknown fields ignored when decoding

Trace files follow the OTLP file exporter format: JSON Lines, each line one complete
TracesData object ({"resourceSpans": [...]}), so a collector or any OTLP tool can read them,
and `load_trace` can read files written by other agents and frameworks too.
"""

import json

# Span kind (opentelemetry-proto trace.proto)
KIND_UNSPECIFIED, KIND_INTERNAL, KIND_SERVER, KIND_CLIENT, KIND_PRODUCER, KIND_CONSUMER = range(6)
# Status code: UNSET on success (the recording-errors rule), ERROR on failure.
STATUS_UNSET, STATUS_OK, STATUS_ERROR = 0, 1, 2


# ---------------------------------------------------------------- values

def any_value(v):
    if isinstance(v, bool):  # before int: bool is a subclass of int
        return {"boolValue": v}
    if isinstance(v, int):
        return {"intValue": str(v)}
    if isinstance(v, float):
        return {"doubleValue": v}
    if isinstance(v, str):
        return {"stringValue": v}
    if isinstance(v, (list, tuple)):
        return {"arrayValue": {"values": [any_value(x) for x in v]}}
    if isinstance(v, dict):
        return {"kvlistValue": {"values": key_values(v)}}
    return {"stringValue": str(v)}


def key_values(attrs):
    return [{"key": k, "value": any_value(v)} for k, v in attrs.items() if v is not None]


def from_any_value(v):
    if "stringValue" in v:
        return v["stringValue"]
    if "boolValue" in v:
        return v["boolValue"]
    if "intValue" in v:
        return int(v["intValue"])
    if "doubleValue" in v:
        return float(v["doubleValue"])
    if "arrayValue" in v:
        return [from_any_value(x) for x in v["arrayValue"].get("values", [])]
    if "kvlistValue" in v:
        return from_key_values(v["kvlistValue"].get("values", []))
    if "bytesValue" in v:
        return v["bytesValue"]
    return None


def from_key_values(kvs):
    return {kv["key"]: from_any_value(kv.get("value", {})) for kv in kvs or []}


# ---------------------------------------------------------------- spans

def encode_span(span, resource, scope):
    """One finished span -> one TracesData object (one line of a trace file)."""
    s = {
        "traceId": span.trace_id,
        "spanId": span.span_id,
        "name": span.name,
        "kind": span.kind,
        "startTimeUnixNano": str(span.start_ns),
        "endTimeUnixNano": str(span.end_ns),
        "attributes": key_values(span.attrs),
    }
    if span.parent_id:
        s["parentSpanId"] = span.parent_id
    if span.links:
        s["links"] = [{"traceId": l["trace_id"], "spanId": l["span_id"],
                       "attributes": key_values(l.get("attrs", {}))} for l in span.links]
    if span.status_code != STATUS_UNSET:
        s["status"] = {"code": span.status_code}
        if span.status_message:
            s["status"]["message"] = span.status_message
    return {"resourceSpans": [{
        "resource": {"attributes": key_values(resource)},
        "scopeSpans": [{"scope": scope, "spans": [s]}],
    }]}


def decode_traces_data(data):
    """TracesData from any producer -> flat span views:
    {trace_id, span_id, parent_id, name, kind, start_ns, end_ns, status_code, status_message,
     attrs, links, resource, scope}
    """
    views = []
    for rs in data.get("resourceSpans", []):
        resource = from_key_values(rs.get("resource", {}).get("attributes"))
        for ss in rs.get("scopeSpans", []):
            scope = ss.get("scope", {}).get("name")
            for s in ss.get("spans", []):
                status = s.get("status", {})
                views.append({
                    "trace_id": s["traceId"].lower(),
                    "span_id": s["spanId"].lower(),
                    "parent_id": (s.get("parentSpanId") or "").lower() or None,
                    "name": s.get("name"),
                    "kind": int(s.get("kind", KIND_UNSPECIFIED)),
                    "start_ns": int(s.get("startTimeUnixNano", 0)),
                    "end_ns": int(s.get("endTimeUnixNano", 0)),
                    "status_code": int(status.get("code", STATUS_UNSET)),
                    "status_message": status.get("message"),
                    "attrs": from_key_values(s.get("attributes")),
                    "links": [{"trace_id": l["traceId"].lower(), "span_id": l["spanId"].lower(),
                               "attrs": from_key_values(l.get("attributes"))}
                              for l in s.get("links", [])],
                    "resource": resource,
                    "scope": scope,
                })
    return views


def load_trace(path):
    """Read an OTLP JSON Lines trace file (ours or anyone's) as flat span views."""
    views = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                views += decode_traces_data(json.loads(line))
    return views
