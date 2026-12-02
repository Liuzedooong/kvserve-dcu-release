import json
import statistics

import torch

from sparse_attn import sparse_gqa_fwd_interface_triton
import sparse_attn

torch.manual_seed(42)
length, heads, dim, topk = 16384, 12, 256, 2048
cases = [(16, 1, 2), (16, 1, 1), (32, 1, 1), (32, 2, 1),
         (32, 4, 1), (64, 2, 1), (64, 4, 1), (32, 2, 2), (64, 4, 2)]
reference = cases[0]
for batch in (1, 2):
    q = torch.randn(batch * length, heads, dim, dtype=torch.bfloat16, device="cuda")
    k, v = [torch.randn(batch * length, 1, dim, dtype=torch.bfloat16, device="cuda")
            for _ in range(2)]
    cu = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * length
    # Generate causal sparse indices spanning the full prefix, and retain the
    # full 2048 token budget. Each row follows the kernel's -1 padding contract.
    row = torch.arange(length, device="cuda", dtype=torch.int32).unsqueeze(1)
    col = torch.arange(topk, device="cuda", dtype=torch.int32).unsqueeze(0)
    index = torch.where(col <= row, (col * (row + 1)) // torch.minimum(row + 1, col.new_tensor(topk)), -1)
    index = index.repeat(batch, 1)
    args = (q, k, v, length, index, cu, dim ** -0.5)
    sparse_attn._get_best_config = lambda _: reference
    expected = sparse_gqa_fwd_interface_triton(*args)
    torch.cuda.synchronize()
    available = []
    for case in cases:
        sparse_attn._get_best_config = lambda _, c=case: c
        try:
            output = sparse_gqa_fwd_interface_triton(*args)
            torch.testing.assert_close(output, expected, atol=0.006, rtol=0.02)
            available.append(case)
        except (RuntimeError, AssertionError, ValueError) as exc:
            print(json.dumps(dict(batch=batch, config=case, error=str(exc)[:350])), flush=True)
    times = {case: [] for case in available}
    for i in range(9):
        for case in available[i % len(available):] + available[:i % len(available)]:
            sparse_attn._get_best_config = lambda _, c=case: c
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            sparse_gqa_fwd_interface_triton(*args)
            end.record()
            end.synchronize()
            times[case].append(begin.elapsed_time(end))
    for case, ms in times.items():
        print(json.dumps(dict(batch=batch, config=case, median_ms=statistics.median(ms), ms=ms)), flush=True)
