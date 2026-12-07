"""Guard native Mooncake fallback when KVServe compression is disabled."""
import json
from pathlib import Path
import sys

results, prefill, decode = [Path(p) for p in sys.argv[1:]]
rows = json.loads(results.read_text())
p, d = prefill.read_text(), decode.read_text()
assert "KVServe P/D compression active" not in p + d
assert "KVServe P/D send req=" not in p + d
assert "KVServe P/D restored req=" not in p + d
assert len(rows) == 3
assert all(row["expected_answer_present"] for row in rows)
print(json.dumps({"mode": "raw", "requests": len(rows), "expected_answers":
                  sum(row["expected_answer_present"] for row in rows),
                  "exact_output": sum(row["same_output"] for row in rows)}, indent=2))
