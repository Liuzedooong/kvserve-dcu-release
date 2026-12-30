#!/usr/bin/env python3
"""Check the codec independently. A real snapshot is optional and is never downloaded."""
import argparse
import csv
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

if not __debug__:
    raise RuntimeError("Do not run these checks with python -O")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import step5_codec as sc
import reference_cpu as ref

HISTORY = json.loads((ROOT / "tests/reference.json").read_text(encoding="utf-8"))
RAW = 218468352  # logical four-head volume, including fan-out for side data


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        for b in iter(lambda: fp.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def capture(path):
    if digest(path) != HISTORY["fixture_sha256"]:
        raise ValueError("wrong 4K capture SHA256")
    with ZipFile(path) as z:
        def read(key, j):
            x = np.load(io.BytesIO(z.read(f"card1/out/ds4k/{key}_{j:02}.npy")), allow_pickle=False)
            assert x.dtype == np.uint8
            return x
        layers = [read("kv", j) for j in range(92)]
        idx = np.stack([read("idx", j) for j in range(3, 92, 4)])
        tail = np.stack([read("tail", j).reshape(-1) for j in range(3, 92, 4)])
    assert hashlib.sha256("".join(ref.sha(x) for x in layers).encode()).hexdigest() == HISTORY["snapshot"]
    return layers, idx, tail


def synthetic():
    def fp8(dims, seed):
        x = torch.randn(dims, generator=torch.Generator().manual_seed(seed))
        return x.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    data = [fp8(dims, 3376 + j) for s in (sc.Geometry(0,64,9,True), sc.Geometry(1,64,9,True))
            for j, dims in sc._layers(s, 4)]
    index = fp8((23,64,8,256), 481)
    tail = torch.randn((23,3584), generator=torch.Generator().manual_seed(612)).bfloat16().view(torch.uint8)
    # Exercise fixed, escape and literal T11 rows, as well as zero DSA groups.
    tail[0, :512] = torch.tensor([0, 63], dtype=torch.uint8).repeat(256)
    tail[1].zero_()
    index[0,0,0] = 0
    return data, index, tail.numpy()


def device_parts(cpu, device):
    layers, index, tail = cpu
    def send(x):
        return torch.from_numpy(x).to(device)
    return sc.Parts(tuple(map(send, layers)), send(index), send(tail))


def host_checks():
    assert digest(ROOT / "kernels/mxzd4c1.hip") == HISTORY["source"]
    assert digest(ROOT / "native/libmxzd4c1.so") == HISTORY["library"]
    with (ROOT / "tests/records.csv").open(encoding="ascii", newline="") as f:
        hist = list(csv.DictReader(f))
    assert len(hist) == 1536
    for col in ("enc_us", "dec_us", "total_us"):
        assert all(float(r[col]) > 0 for r in hist)
    assert all(abs(float(r["enc_us"]) + float(r["dec_us"]) - float(r["total_us"])) < 1e-4 for r in hist)
    b = HISTORY["bytes"]
    assert RAW == b["raw"] and b["main"] + b["aux"] + b["tail"] == b["wire"]
    assert [(s.n, s.g) for s in [sc.Geometry(p,64,9,True) for p in (0,1)]] == [(1019,281),(1074,294)]
    assert [(s.n, s.g) for s in [sc.Geometry(p,2048,9,True) for p in (0,1)]] == [(22843,5737),(24882,6246)]
    assert all(len(x) == 1 for x in sc.select_mask(sc.HEADS, "one"))
    s = sc.Geometry(0,64,9,True)
    good = [s.main_min, 0, s.n, s.g, sc.MAIN4]
    s.check_main(good, sc.MAIN4, good[0])
    for bad, size in [(good, good[0] - 16), (good[:-1] + [sc.MAIN128], good[0]),
                      ([16] + good[1:], 16)]:
        expect_rejection(lambda: s.check_main(bad, sc.MAIN4, size))
    times = [median(float(r[c]) for r in hist) for c in ("enc_us","dec_us","total_us")]
    print("HISTORICAL events only", len(hist), "median us", [round(x,3) for x in times],
          "GB/s", [round(RAW / x / 1000, 2) for x in times], flush=True)


def expect_rejection(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


def check_reference(cpu, real, packet=None, restored=None):
    layers, idx, tail = cpu
    assert idx.shape == (23,64,8,256) and tail.shape == (23,7168)
    main_bytes = aux_bytes = tail_bytes = 0
    for p, (lo, hi) in enumerate(((0,11),(11,23))):
        s = sc.Geometry(p,64,9,True)
        t = ref.original(torch.from_numpy(tail[lo:hi]))
        side = ref.rec4(*ref.q4(idx[lo:hi],4))
        if packet:
            buf = packet.index[p].cpu().numpy().tobytes()
            assert np.array_equal(ref.unpack4(buf, s.npages, 4), side)
            ref.inspect(packet.tail[p].cpu().numpy().tobytes(), t, 4*p)
        for h in range(4):
            i = 4*p + h
            levels = [3 if h in heads else 2 for heads in sc.HEADS[46*p:46*p+46]]
            check = ref.reference(ref.frame(layers, p, h, levels))
            size = s.main_min + int(check[1].sum())
            restored_hash = ref.expected(SimpleNamespace(pp=p,h=h), layers, levels)
            main_bytes += size
            aux_bytes += s.ib
            tail_bytes += t[0]
            if real:
                old = HISTORY["frames"][i]
                assert (size, s.ib, t[0]) == (old["main"],old["index"],old["pending"])
                assert check[0] == old["lc_symbol_payload_sha256"], ("LC", i)
                assert restored_hash == old["restored"], ("MixHQ", i)
                assert ref.sha(np.ascontiguousarray(side)) == old["idx_restored"], ("DSA", i)
                if packet:
                    assert ref.sha(buf) == old["int4_blob"], ("INT4", i)
            if packet:
                ref.audit(packet.main[i].cpu().numpy().tobytes(), check)
                dest = restored[h]
                got = hashlib.sha256()
                for x in dest.layers[p*46:p*46+46]:
                    got.update(x.cpu().numpy())
                assert got.hexdigest() == restored_hash, ("main decode", i, got.hexdigest(), restored_hash)
                assert np.array_equal(dest.index[lo:hi].cpu().numpy().reshape(-1,8,256), side), ("side", i)
                assert np.array_equal(dest.tail[lo:hi].cpu().numpy(), tail[lo:hi]), ("tail", i)
            print(f"frame {i} OK, main {size}, index {s.ib}, T11 {t[0]}", flush=True)
    total = main_bytes + aux_bytes + tail_bytes
    if real:
        assert total == HISTORY["bytes"]["wire"]
    if packet:
        assert total == packet.nbytes(replicated=True)
        assert main_bytes + (aux_bytes + tail_bytes) // 4 == packet.nbytes()
    print("logical bytes", RAW, total, "ratio", round(RAW / total, 6),
          "non-replicated encoded bytes", main_bytes + (aux_bytes + tail_bytes) // 4, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="only validate host reference and historical records")
    ap.add_argument("--fixture", type=Path, help="the original step5_dsa4k_input.zip (not shipped)")
    ap.add_argument("--lib-dir", type=Path, help="rebuilt libraries")
    args = ap.parse_args()
    torch.set_num_threads(1)
    host_checks()
    cpu = capture(args.fixture) if args.fixture else synthetic()
    print("DATA", "recorded Step5 4096" if args.fixture else "synthetic 4096", flush=True)
    if args.cpu:
        check_reference(cpu, bool(args.fixture))
        print("PASS CPU reference only")
        return
    enc = sc.Step5Codec(args.lib_dir)
    dec = sc.Step5Codec(args.lib_dir)
    src = device_parts(cpu, enc.device)
    expect_rejection(lambda: enc.encode(replace(src, layers=src.layers[:-1])))
    pkt = enc.encode(src).clone()
    expect_rejection(lambda: dec.decode(replace(pkt, main=(pkt.main[0][:-16],)+pkt.main[1:])))
    expect_rejection(lambda: dec.decode(replace(pkt, layout="128k")))
    expect_rejection(lambda: dec.decode(replace(pkt, index=pkt.index[:-1])))
    dst = dec.decode(pkt)
    check_reference(cpu, bool(args.fixture), pkt, dst)
    print("PASS DCU 4K MZC1 + SAX9 + T11 and negative tests")


if __name__ == "__main__":
    main()
