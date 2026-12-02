"""Compare FP8 frames and FP8 writeback on captured Qwen3.8 pages.

Run inside the release image with a materialized P/D plan at /capture.
The measurements include host completion and exclude model work and IB.
"""
import argparse
from contextlib import redirect_stdout
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

PARTS = ("k", "v")


def measure(enc, dec, repeats, raw_bytes):
    samples = ([], [], [])
    for _ in range(repeats):
        start = time.perf_counter_ns()
        wire_bytes = enc()
        midpoint = time.perf_counter_ns()
        dec()
        end = time.perf_counter_ns()
        for buf, value in zip(samples, (midpoint-start,end-midpoint,end-start)):
            buf.append(value / 1000)
    stats = {}
    for key, sample in zip(("encode","decode","roundtrip"), samples):
        center = statistics.median(sample)
        stats[key] = {"p50_us": center, "GB_s": raw_bytes / center / 1000,
                      "p95_us": sorted(sample)[int(.95*len(sample))-1]}
    return dict(stats=stats, raw_bytes=raw_bytes, wire_bytes=wire_bytes,
                compression_ratio=raw_bytes/wire_bytes, repeats=repeats)


def pd_case(fixture, repeats, rank):
    sys.path.insert(0, "/capture/lc-overlay")
    os.environ.update(QWEN_PD_SPLIT="mixhq", QWEN_PD_SCHEDULE="direct",
                      QWEN_PD_CURRENT_PATH="1", QWEN_PD_LC_WRITEBACK="1",
                      QWEN_PD_D256_SERVICE="on", QWEN_D256_PAGE_BASE="1",
                      KVSERVE_OLD_LC_META_PATH="/capture/lc-build/lc_opt_meta.json")
    spec=importlib.util.spec_from_file_location("pd_lc", "/capture/mooncake-package/kvserve.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from qwen_direct_early import SplitFrames
    pages=fixture["meta"]["pages"]
    order={"k": "token", "v": os.environ.get("KVSERVE_V_LAYOUT","channel")}
    stored={}
    for p in PARTS:
        x=fixture[p].to("cuda")
        stored[p]=(x if order[p]=="token" else x.transpose(-1,-2)).contiguous().view(torch.uint8).flatten(2)
    destination={p:torch.full_like(stored[p], 17) for p in PARTS}
    layout=[]
    for p in PARTS:
        for layer in fixture["meta"]["layers"]:
            layout.append(("attention",p,layer,"torch.uint8",
                           (1,64,256) if order[p]=="token" else (1,256,64),16384))
    raw_bytes=pages*12*16384*2
    def make(parts):
        buffers=module.LCBuffers(0, 32 << 20)
        buffers.mask=None
        views=[v for p in PARTS for v in parts[p].unbind()]
        return buffers, SplitFrames(buffers,layout,views,rank,pages,"fp8_e5m2",tp_size=2)
    source, encoder=make(stored)
    target, decoder=make(destination)
    verifier=getattr(decoder.fused.d256.restore_lib,'qwen_e5m2_selfcheck',None)
    if verifier is not None:
        import ctypes
        verifier.argtypes=[ctypes.c_void_p]*3
        verifier.restype=ctypes.c_int
        errors=torch.zeros((),dtype=torch.int32,device=decoder.runtime.device)
        assert verifier(decoder.fused.bf16_fp8.data_ptr(),errors.data_ptr(),torch.cuda.current_stream().cuda_stream)==0
        mismatches=errors.item()
        assert mismatches==0, ('BF16 lookup conversion mismatch',mismatches)

    indices=torch.randperm(pages,generator=torch.Generator().manual_seed(5)).cuda()
    state=None
    actual=indices
    tokens=len(actual)*64
    def enc(room=382):
        nonlocal state
        with torch.cuda.stream(source.stream):
            state=encoder.encode(actual,tokens,False,room,source.wire)
        source.stream.synchronize()
        return state[0]
    def dec(room=382):
        with torch.cuda.stream(target.stream):
            decoder.restore(actual,state[0],state[2],room,wire=source.wire)
        target.stream.synchronize()

    actual=indices[:3]
    tokens=len(actual)*64
    enc(); dec()
    untouched=indices[3:]
    assert all(torch.all(v[:,untouched]==17).item() for v in destination.values())
    assert state[2][0]==tokens
    actual=indices
    tokens=pages*64
    for _ in range(12):
        enc(); dec()
    from hashlib import sha256
    def digest(t):
        return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    stats=measure(enc,dec,repeats,raw_bytes)
    result={}
    frame0=source.wire
    frame1=torch.empty_like(frame0)
    calls=0
    native=getattr(decoder.fused,"restore_lc_frame",None)
    if native is not None:
        def wrapped(*args):
            nonlocal calls
            calls+=1
            return native(*args)
        decoder.fused.restore_lc_frame=wrapped
    for case, count in enumerate(((16,0),(35,0),(44,0),(24,0),(43,0),(36,0),(16,0),(39,0),(44,13),(35,17),(44,0),(36,0))):
        count,trim=count
        tokens=count*64-trim
        start=calls
        actual=torch.randperm(pages,generator=torch.Generator().manual_seed(53+case)).cuda()[:count].contiguous()
        source.wire=(frame0,frame1)[case%2]
        target.stream.wait_stream(torch.cuda.current_stream())
        source.stream.wait_stream(torch.cuda.current_stream())
        for _ in range(3):
            enc()
            dec()
        used=state[0]
        raw=2*count*12*64*256
        result[str(case)] = {'pages':count,'tokens':tokens,'raw':raw,'wire':used,
                             'hashes':{'frame':digest(source.wire[:used]), **{p:digest(t) for p,t in destination.items()}},
                             'direct_calls':calls-start}
        if native is not None:
            assert (calls-start)>0 if count%4==0 and not trim else (calls-start)==0, (case, count, calls-start)
    source.wire=frame0
    tokens=pages*64
    actual=indices
    enc()
    dec()
    rooms=(382,384,470,502,478)
    def hashes():
        return (digest(source.wire[:state[0]]), *(digest(destination[p]) for p in PARTS))
    frame_and_restore=hashes()
    for room in rooms[1:]:
        enc(room); dec(room)
        assert hashes()==frame_and_restore, ("Room changed KV frame or writeback", room)
    stats["tested_rooms"]=rooms
    stats["kv_head"]=encoder.head
    stats["levels"]={p:encoder.fused.levels[p].flatten().tolist() for p in PARTS}
    assert state[2][2] and state[2][4]
    for offset in (0,(state[2][1]+encoder._shape(pages,tokens)[3]+7)&~7):
        header=source.wire[offset:offset+8]
        before=header.clone()
        header[0].bitwise_xor_(1)
        target.stream.wait_stream(torch.cuda.current_stream())
        try:
            dec()
        except (ValueError, RuntimeError) as error:
            assert "Invalid" in str(error),str(error)
        else:
            raise AssertionError("Invalid header accepted")
        header.copy_(before)
        target.stream.wait_stream(torch.cuda.current_stream())
    dec()
    native=encoder.fused.d256
    stats["native_mapped"]=getattr(native,"completion",None) is not None
    stats["blob_hashes"]={p:digest(t) for p,t in destination.items()}
    stats["bad_header_rejected"]=True
    stats["key_fused"]=getattr(native,"fuses_key",False)
    stats["explicit_k_buffer_bytes"]=native.key_scratch.numel()*native.key_scratch.element_size() if native.key_scratch is not None else 0
    if stats["key_fused"]:
        assert stats["explicit_k_buffer_bytes"]==0
    if hasattr(native,"close"):
        native.close()
    return {"stats":stats,"payloads":result}


def main():
    import logging
    from hashlib import sha256
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",required=True,type=Path)
    p.add_argument("--rank",type=int,choices=(0,1),default=0,help="Logical TP2 rank to test on the single DCU.")
    p.add_argument("--iterations",type=int,default=240)
    p.add_argument("--baseline",type=Path,help="Require byte-identical frame and writeback compared with this test result.")
    p.add_argument("--expect-fused",action="store_true",help="Require zero explicit K intermediate bytes.")
    args=p.parse_args()
    if args.iterations<20:
        p.error("--iterations must be at least 20")
    logging.basicConfig(level=logging.INFO)
    torch.cuda.set_device(0)
    data=torch.load(args.fixture,map_location="cpu",weights_only=True)
    assert data["meta"]["pages"]==44 and len(data["meta"]["layers"])==12
    with redirect_stdout(sys.stderr):
        result=pd_case(data,args.iterations,args.rank)
    if args.expect_fused:
        assert result["stats"]["key_fused"] and result["stats"]["explicit_k_buffer_bytes"]==0
    if args.baseline:
        previous=json.loads(args.baseline.read_text())
        assert result["payloads"]==previous["payloads"]
        assert result["stats"]["blob_hashes"]==previous["stats"]["blob_hashes"]
    result["native_sha256"]={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(Path("/capture/d256").glob("*.so"))}
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    main()
