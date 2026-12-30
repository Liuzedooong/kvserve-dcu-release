#!/usr/bin/env python3
"""Optional, fixed-input 4K HIP-event smoke benchmark. No graph capture."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch

from check import RAW, capture, check_reference, device_parts, sc, synthetic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", type=Path, help="known 4K KV capture, defaults to a synthetic input")
    ap.add_argument("--lib-dir", type=Path)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iterations", type=int, default=32)
    args = ap.parse_args()
    if not 1 <= args.iterations <= 10000 or not 1 <= args.warmup <= 1000:
        ap.error("invalid warm-up or iteration count")
    torch.set_num_threads(1)
    cpu = capture(args.fixture) if args.fixture else synthetic()
    # The initial pass binds exact input sizes for subsequent replays with
    # identical contents. Every timed encode writes a fresh packet.
    with torch.cuda.stream(torch.cuda.Stream()):
        codec = sc.Step5Codec(args.lib_dir)
        src = device_parts(cpu, codec.device)
        codec._check_parts(src, 4, True)
        dest = tuple(codec._output() for _ in codec.heads)
        scratch = codec._buffers()
        enc = codec._jobs((src,), scratch, False)
        enc.submit()
        enc.check()
        packet = codec._slices(scratch, False)
        dec = codec._jobs(dest, packet, True)
        a,b,c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        rows = []
        for i in range(-args.warmup, args.iterations):
            enc.err.zero_()
            dec.err.zero_()
            a.record()
            enc.submit()
            b.record()
            dec.submit()
            c.record()
            codec.stream.synchronize()
            dec.check()
            enc.check()
            if i >= 0:
                rows.append([1000 * x.elapsed_time(y) for x,y in ((a,b),(b,c),(a,c))])
        codec._slices(packet, True)
        check_reference(cpu, bool(args.fixture), packet, dest)
    us = [median(values) for values in zip(*rows)]
    print(json.dumps(dict(scope="one DCU / fixed logical page order / no graph / HIP events",
                          data="Step5 capture" if args.fixture else "synthetic", iterations=len(rows),
                          warmup=args.warmup, logical_bytes=RAW, encoded_bytes=packet.nbytes(True),
                          ratio=RAW/packet.nbytes(True),
                          operations=["encode","restore","round_trip"],
                          median_us=us, logical_GBps=[RAW/1000/t for t in us])))


if __name__ == "__main__":
    main()
