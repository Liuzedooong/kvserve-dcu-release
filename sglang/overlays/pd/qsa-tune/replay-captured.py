import json
from pathlib import Path
import statistics

import torch

from sparse_attn_gfx936 import sparse_gqa_fwd_interface_triton as baseline
from sparse_attn_selected import sparse_gqa_fwd_interface_triton as selected

paths = sorted(Path("/qsa-captures").glob("prefill-*.pt"))
assert len(paths) == 2, paths
for path in paths:
    data, length, scale, kscale, vscale = torch.load(path, weights_only=True)
    q, k, v, indices, cu = [t.cuda() for t in data]
    args = (q, k, v, length, indices, cu, scale, kscale, vscale)
    expected = baseline(*args)
    actual = selected(*args)
    torch.testing.assert_close(actual, expected, atol=0.006, rtol=0.02)
    diff = (actual.float() - expected.float()).abs()
    assert torch.isfinite(actual).all().item()
    measured = {name: [] for name in ("baseline", "kpack2")}
    variants = [("baseline", baseline), ("kpack2", selected)]
    for step in range(9):
        for name, variant in variants[::(-1 if step % 2 else 1)]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            variant(*args)
            end.record()
            end.synchronize()
            measured[name].append(start.elapsed_time(end))
    print(json.dumps(dict(shape=list(q.shape), indices=list(indices.shape), max_abs_diff=diff.max().item(),
                          medians_ms={k:statistics.median(v) for k,v in measured.items()}, rounds=measured)),
          flush=True)
