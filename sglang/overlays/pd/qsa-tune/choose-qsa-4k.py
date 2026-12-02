from collections import defaultdict
import json
from pathlib import Path
from statistics import geometric_mean

root = Path(__file__).resolve().parent
groups = defaultdict(dict)
for line in (root / "replay-4k.log").read_text().splitlines():
    if not line.startswith("{"):
        continue
    row = json.loads(line)
    if "median_ms" in row:
        config = row["config"]
        key = config if isinstance(config, str) else tuple(config)
        groups[(row["batch"], row["randomize"])][key] = row["median_ms"]
assert len(groups) == 4
common = set.intersection(*[set(group) for group in groups.values()]) - {"baseline"}
assert common
ratios = {c: [v[c] / v["baseline"] for v in groups.values()] for c in common}
selected = min(common, key=lambda c: (max(ratios[c]), geometric_mean(ratios[c]), repr(c)))
assert max(ratios[selected]) < 0.98, ratios[selected]
p = root / "sparse_attn_candidate.py"
s = p.read_text()
start = s.index("def sparse_gqa_fwd_interface_triton")
end = s.index("def _sparse_gqa_chunk_prefill")
fn = s[start:end]
marker = '    if _tune:\n'
assert fn.count(marker) == 1
fn = fn.replace(marker, '''    if (
        not _tune and device_arch == "gfx936" and not kv_is_fp8
        and head_dim == 256 and group_size == 12 and max_seqlen_k == 4096
        and indices.shape[-1] == 2051
    ):
        _tune = ''' + repr(selected) + '\n' + marker)
(root / "sparse_attn_4k_selected.py").write_text(s[:start] + fn + s[end:])
result = [{"batch": group[0], "randomized_indices": group[1],
           "baseline_ms": val["baseline"], "selected_ms": val[selected]}
          for group, val in sorted(groups.items())]
(root / "4k-selection.json").write_text(json.dumps({"selected": selected, "replays": result}, indent=2) + "\n")
print(json.dumps(dict(selected=selected, cases=result)), flush=True)
