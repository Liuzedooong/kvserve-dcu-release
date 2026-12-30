#!/usr/bin/env python3
"""One-DCU synthetic 128K layout test, not a serving benchmark."""
import argparse
import gc
from pathlib import Path
import sys

import numpy as np
import torch

if not __debug__:
    raise RuntimeError("run without -O")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from step5_codec import Step5Codec, Parts, _layers
from short_codes import ShortCodes
import reference_cpu as ref


def make(codec):
    # Logical page order. A deterministic 8-page pattern exercises both sides of
    # the 2044 + 4 boundary and the final partial group of a 9-page window.
    s = codec.shapes[0]
    rng = torch.Generator().manual_seed(214 + s.pp)
    device = codec.device

    def fp8(shape, idx=False):
        x = torch.randn(shape, generator=rng) * (0.25 if idx else 1.0)
        if idx:
            x[..., 0] = 3.5
            x[..., 5:44] = 0
        return x.to(torch.float8_e4m3fn).view(torch.uint8)

    out = []
    for j, dims in _layers(s, 1):
        if j % 4 == 3:
            tile = fp8((8, *dims[1:])).to(device)
            out.append(tile.repeat(256, 1, 1, 1))
        else:
            out.append(fp8(dims).to(device))
    idx = fp8((s.full,8,8,256), True).to(device).repeat(1,256,1,1)
    tail = torch.randn((s.full,3584), generator=rng).bfloat16().view(torch.uint8).to(device)
    return Parts(tuple(out),idx,tail)


def part(src, suffix, window):
    sel = slice(2044,None) if suffix else slice(None,2044)
    layers = tuple(t[sel] if t.ndim == 4 else (t[:window] if suffix else None) for t in src.layers)
    return Parts(layers, src.index[:,sel].contiguous(), src.tail if suffix else None)


def compare(a,b):
    for x,y in zip(a.layers+(a.index,a.tail), b.layers+(b.index,b.tail)):
        if x is None:
            assert y is None
        else:
            assert x.shape == y.shape and torch.equal(x,y)


def reference(src, dst, codec):
    assert torch.equal(src.tail,dst.tail)
    for off,(a,b) in enumerate(zip(src.layers,dst.layers)):
        layer_id = codec.shapes[0].pp*46 + off
        lev = 3 if codec.heads[0] in codec.high[layer_id] else 2
        if a.ndim == 4:
            v = a[:8].cpu()
            expected = torch.cat((ref.ref(v[..., :192],True,lev),ref.ref(v[...,192:],False,lev)),dim=-1)
            assert torch.equal(b[:8].cpu(),expected) and torch.equal(b[-8:].cpu(),expected)
        else:
            v = a.cpu()
            expected = torch.stack((ref.ref(v[:,0],True,lev),ref.ref(v[:,1],False,lev)),dim=1)
            assert torch.equal(b.cpu(),expected)
    dsa = ref.rec4(*ref.q4(src.index[:,:8].cpu().contiguous().numpy(),4))
    assert np.array_equal(dst.index[:,:8].cpu().numpy().reshape(-1,8,256), dsa)


def check_one(args, pp):
    param = dict(pp=pp, head=(pp+1)%4, profile="one", lib_dir=args.lib_dir)
    full = Step5Codec(mode="full", **param)
    src = make(full)
    whole = full.encode(src)
    got, = full.decode(whole)
    reference(src,got,full)
    print("full 128K", full.layout, "reference OK", flush=True)
    del whole
    hist = Step5Codec(mode="history", **param)
    past = hist.encode(part(src, False, 0))
    early, = hist.decode(past.clone())
    compare(early, part(got,False,0))
    del early
    print("history",hist.layout,"2044-page match",flush=True)
    for version in ("w27","h88"):
        ext = ShortCodes(hist, version=version)
        tiny = ext.compact(past)
        assert tiny.nbytes() <= past.nbytes() and tiny.wm and tiny.wi
        recovered = ext.expand(tiny)
        assert torch.equal(recovered.main[0],past.main[0])
        assert torch.equal(recovered.index[0],past.index[0])
        print(version, "short codes restored byte-for-byte", tiny.wm, tiny.wi, flush=True)
        del recovered,tiny
    for window in (8,9):
        late = Step5Codec(mode="suffix",window=window,**param)
        sub = late.encode(part(src,True,window))
        end, = late.decode(sub)
        compare(end,part(got,True,window))
        print("suffix",late.layout,"4-page match",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib-dir",type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for pp in (0,1):
        check_one(args,pp)
        gc.collect()
    print("PASS 128K full, history, suffix 8/9, optional W27 and h88")
