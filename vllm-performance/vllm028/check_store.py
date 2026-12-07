"""Require observed successful Store reads and writes on the shared runtime."""
from collections import Counter
import json
from pathlib import Path
import sys

path, prefix = Path(sys.argv[1]), sys.argv[2]
events = [json.loads(line) for line in
          (path / "mooncake_adapter" / f"{prefix}-store-int4-int4-events.jsonl").read_text().splitlines()]
run = path / "workload" / f"run-{prefix}-store-int4"
summary = json.loads((run / "summary.json").read_text())
assert summary["status"] == "complete" and summary["measured"] == 32
assert summary["peak_inflight"] == 8
counts = Counter(e["event"] for e in events)
config = [e for e in events if e["event"] == "kvserve_runtime"]
assert len(config) == 1 and config[0]["encode_backend"] == "fused_native"
assert config[0]["restore_backend"] == "paged"
assert counts["fatal_error"] == 0 and counts["provider_route"] > 0
puts = [e for e in events if e["event"] == "put"]
gets = [e for e in events if e["event"] == "get"]
assert puts and all(e["keys"] == e["ok"] for e in puts)
assert gets and not sum(e["misses"] for e in gets)
print(json.dumps({
    "summary": {k: v for k, v in summary.items() if k != "request_ids"},
    "codec": config[0]["codec_format"],
    "put_objects": sum(e["ok"] for e in puts),
    "get_batches": len(gets),
    "get_blocks": sum(e["hits"] for e in gets),
    "get_misses": 0,
    "restored_tokens": sum(e["restored_tokens"] for e in gets),
    "put_raw_bytes": sum(e["raw_bytes"] for e in puts),
    "put_payload_bytes": sum(e["payload_bytes"] for e in puts),
    "get_payload_bytes": sum(e["returned_payload_bytes"] for e in gets),
}, indent=2))
