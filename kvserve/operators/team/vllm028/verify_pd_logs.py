"""Verify the selected profile, physical P/D transfers and GPU restoration."""
import json
from pathlib import Path
import re
import sys

results, prefill, decode = [Path(p) for p in sys.argv[1:]]
rows = json.loads(results.read_text())
p = prefill.read_text()
d = decode.read_text()
match = (r"KVServe P/D compression active: "
         r"(dcu-(int4-g128|int8-g128|mixhq4-bitpack4|hadamard-mixhq4-bitpack4)-v1-[a-f0-9]+) pages=")
p_profile = re.search(match, p)
d_profile = re.search(match, d)
assert p_profile and d_profile and p_profile.group(1) == d_profile.group(1), (
    "P/D profile fingerprint mismatch"
)
mode = p_profile.group(2)
expected_fraction = 17 if mode == "int4-g128" else 33
assert len(rows) == 3
assert "KVServe P/D send failed" not in p
for row in rows:
    key = re.escape(row["request_id"])
    sent = re.findall(
        rf"KVServe P/D send req=\S*{key}\S* pages=(\d+) bytes=(\d+) raw_bytes=(\d+)", p
    )
    received = re.findall(
        rf"KVServe P/D restored req=\S*{key}\S* pages=(\d+)", d
    )
    assert len(sent) == len(received) == 1, row["request_id"]
    pages, payload, raw = map(int, sent[0])
    assert pages > 0 and int(received[0]) == pages
    if mode in ("int4-g128", "int8-g128"):
        assert payload * 64 == raw * expected_fraction
    else:
        one_page = raw // pages
        assert one_page % 512 == 0
        assert payload == pages * (16 + one_page // 4 + one_page // 512)
    assert row["expected_answer_present"]
    row.update(pages=pages, bytes=payload, raw_bytes=raw, compression_ratio=raw / payload)
print(json.dumps({"profile": p_profile.group(1), "mode": mode, "requests": rows}, indent=2))
