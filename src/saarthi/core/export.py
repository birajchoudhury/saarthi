"""Send trace files to any OpenTelemetry collector over OTLP/HTTP (JSON), with the standard library.

Each line of a trace file is already a complete OTLP TracesData object, which is the same
JSON shape as an export request, so exporting is one POST per line to /v1/traces.

    python -m saarthi.core.export traces/                                   # localhost:4318
    python -m saarthi.core.export traces/ --endpoint http://collector:4318
"""

import sys
import urllib.request
from pathlib import Path

DEFAULT_ENDPOINT = "http://localhost:4318"  # the OTLP/HTTP default port


def export_file(path, endpoint=DEFAULT_ENDPOINT, timeout=10):
    """POST every line of one trace file; returns the number of requests sent."""
    url = endpoint.rstrip("/") + "/v1/traces"
    sent = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            request = urllib.request.Request(
                url, data=line.strip().encode("utf-8"), method="POST",
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise RuntimeError(f"{url} answered {response.status}")
            sent += 1
    return sent


def main(argv):
    endpoint = DEFAULT_ENDPOINT
    if "--endpoint" in argv:
        i = argv.index("--endpoint")
        endpoint = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    files = []
    for p in map(Path, argv or ["traces"]):
        files += sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    total = sum(export_file(f, endpoint) for f in files)
    print(f"sent {total} span batches from {len(files)} trace files to {endpoint}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
