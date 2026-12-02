import json
import random
import statistics

import torch

from sparse_attn_gfx936 import sparse_gqa_fwd_interface_triton as baseline
from sparse_attn_candidate import sparse_gqa_fwd_interface_triton as candidate

LENGTH = 4096
DIM = 256
BLOCKS = 512
RATIO = 4
TOPK = BLOCKS * RATIO + RATIO - 1
BASE = (16, 1, 2, 0, 1, "", False)
CONFIGS = [
    BASE, (16, 1, 1, 0, 1, "", False), (16, 1, 2, 0, 2, "", False), (16, 1, 1, 16, 1, "", False), (16, 1, 1, 16, 2, "", False),
    (16, 1, 1, 0, 2, "", False), (16, 2, 1, 16, 1, "", False),
    (16, 2, 1, 16, 2, "", False), (16, 4, 1, 16, 1, "", False),
    (32, 1, 1, 16, 2, "", False), (32, 2, 1, 16, 2, "", False),
    (32, 4, 1, 16, 2, "", False), (64, 4, 1, 16, 2, "", False),
    (16, 1, 1, 0, 1, ".cg", False), (16, 1, 1, 0, 1, ".ca", False),
    (16, 1, 1, 0, 1, "", True), (16, 1, 1, 16, 2, "", True),
    (16, 1, 1, 16, 2, ".cg", False),
]
torch.manual_seed(42)
torch.set_num_threads(4)


def sparse_indices(batch, randomize):
    row = torch.arange(LENGTH, device="cuda", dtype=torch.int32)[:, None]
    col = torch.arange(BLOCKS, device="cuda", dtype=torch.int32)[None, :]
    complete = (row + 1) // RATIO
    selected = torch.minimum(complete, col.new_tensor(BLOCKS))
    if randomize:
        # Odd stride is a permutation modulo 4096. Sort the selected source
        # ranks into contiguous output columns while preserving score order.
        offsets = torch.arange(LENGTH // RATIO, device="cuda", dtype=torch.int32)[None, :]
        perm = ((offsets * 733 + row * 151) & (LENGTH // RATIO - 1))
        keys = torch.where(perm < complete, offsets, LENGTH)
        positions = torch.topk(keys, BLOCKS, largest=False, sorted=True).indices
        blocks = perm.gather(1, positions)
    else:
        blocks = col * complete // selected.clamp(min=1)
    cols = torch.arange(TOPK, device="cuda", dtype=torch.int32)[None, :]
    full = selected * RATIO
    chosen = blocks.gather(1, (cols // RATIO).clamp(max=BLOCKS-1).expand(LENGTH, -1).long())
    tokens = torch.where(cols < full, chosen * RATIO + cols % RATIO, complete * RATIO + cols - full)
    return torch.where(cols < full + (row + 1) % RATIO, tokens, -1).repeat(batch, 1).contiguous()


def measure(batch, randomize):
    rows = batch * LENGTH
    q = torch.randn(rows, 12, DIM, dtype=torch.bfloat16, device="cuda")
    k, v = (torch.randn(rows, 1, DIM, dtype=torch.bfloat16, device="cuda") for _ in range(2))
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * LENGTH
    args = (q, k, v, LENGTH, sparse_indices(batch, randomize), cu, DIM**-0.5)
    expected = baseline(*args)
    valid = {"baseline": lambda: baseline(*args)}
    for cfg in CONFIGS:
        try:
            actual = candidate(*args, _tune=cfg)
            torch.testing.assert_close(actual, expected, atol=0.006, rtol=0.02)
            valid[cfg] = lambda config=cfg: candidate(*args, _tune=config)
        except (AssertionError, RuntimeError, ValueError) as exc:
            print(json.dumps(dict(batch=batch, randomize=randomize, config=cfg, error=str(exc)[:550])), flush=True)
    durations = {key: [] for key in valid}
    order = list(valid)
    rng = random.Random(74)
    for _ in range(9):
        rng.shuffle(order)
        for key in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            valid[key]()
            end.record()
            end.synchronize()
            durations[key].append(begin.elapsed_time(end))
    for cfg, ms in durations.items():
        print(json.dumps(dict(batch=batch, randomize=randomize, config=cfg, median_ms=statistics.median(ms), ms=ms)), flush=True)


for batch in (4, 8):
    for randomize in (True, False):
        measure(batch, randomize)
