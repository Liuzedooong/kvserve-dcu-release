# Numerical LC67 component verification; requires a free DCU and the pinned image.
import os,sys,json,time,ctypes as C
from pathlib import Path
import argparse
p=argparse.ArgumentParser();p.add_argument('--runtime',required=True);p.add_argument('--rank',type=int,default=0);p.add_argument('--tp-size',type=int,choices=(2,4),default=4);a=p.parse_args();runtime=Path(a.runtime).resolve()
sys.path.insert(0,str(runtime/'overlay'))
os.environ['KVSERVE_DCU_NATIVE_DIR']=str(runtime/'native')
import torch
from lc67_codec import LC67Codec,CAPACITY,FRAME_OFFSET,bind,call,P,I
from lc67_reference import reference
from profile_factory import create_codecs
from qwen_mixhq_profile import MIXHQ_PROFILE
os.environ['KVSERVE_COMPOSED_CODEC']='lc67'
torch.cuda.set_device(0);torch.manual_seed(20261124)
stream=torch.cuda.Stream()
with torch.cuda.stream(stream):
    full=[torch.randn((128,1,64,256) if p==0 else (128,1,256,64),dtype=torch.bfloat16,device='cuda').to(torch.float8_e5m2).view(torch.uint8) for l in range(12) for p in (0,1)]
    qsa=[torch.randn(128,2048,dtype=torch.bfloat16,device='cuda') for _ in range(12)]
    groups={'kv':[(torch.uint8,full,True),(torch.bfloat16,qsa,False)],'state':[
        (torch.float32,[torch.empty(128,128,dtype=torch.float32,device='cuda')],True),
        (torch.bfloat16,[torch.empty(128,128,dtype=torch.bfloat16,device='cuda')],True)]}
    profile,codecs=create_codecs(groups,stream,'composed',rank=a.rank,tp_size=a.tp_size)
    codec=codecs['kv'].inner
    assert isinstance(codec,LC67Codec) and profile.wire_format.endswith(MIXHQ_PROFILE)
    wire=torch.empty(32,CAPACITY,dtype=torch.uint8,device='cuda');codec.bind(wire)
stream.synchronize()
records=[]
for iteration,count in enumerate((1,3,4,5,8,16,31,32,1,32,3,32)):
    rows=torch.randperm(40,generator=torch.Generator().manual_seed(count+iteration*100))[:count].tolist()
    with torch.cuda.stream(stream):expected,codes,stats=reference(codec,rows)
    stream.synchronize();codec.encode(wire,rows);sizes=codec.encoded_lengths(count)
    for side in (0,1):
        n=codes[side].numel();actual=codec.codes[side][:n]
        assert torch.equal(actual,codes[side]),('code mismatch',count,side,(actual!=codes[side]).sum().item())
        for actual,ref in zip((codec.minimum[side],codec.scale[side]),stats[side]):
            assert torch.equal(actual[:ref.numel()].view(torch.int16),ref.view(torch.int16)),('stats mismatch',count,side)
    # Compare the batched inline packet's LC frame with the unmodified opt67 entry.
    tuned=bind(codec.encode_lib,'qwen_lc_tuned',[P,I]+[P]*6+[I])
    for slot in range(count):
        with torch.cuda.stream(stream):
            frame=torch.empty(24*16384+56,dtype=torch.uint8,device='cuda');scratch=torch.empty(24*16384,dtype=torch.uint8,device='cuda');lens=torch.empty(24,dtype=torch.int16,device='cuda');offsets=torch.empty(24,dtype=torch.int32,device='cuda');used=torch.empty(1,dtype=torch.int32,device='cuda')
            call(tuned,codec.symbols.data_ptr()+slot*24*16384,24,frame.data_ptr(),scratch.data_ptr(),lens.data_ptr(),offsets.data_ptr(),used.data_ptr(),stream.cuda_stream,1663)
        stream.synchronize();n=used.item()
        assert sizes[slot]==FRAME_OFFSET+n and torch.equal(frame[:n],wire[slot,FRAME_OFFSET:FRAME_OFFSET+n]),('LC frame mismatch',slot)
    dest=list(range(64,64+count));codec.decode(wire,list(enumerate(dest)))
    for layer in range(12):
        for part in (0,1):
            actual=full[layer*2+part][dest,0]
            ref=expected[part][layer]
            if part:actual=actual.transpose(-1,-2)
            assert torch.equal(actual,ref),('restore mismatch',count,layer,part,(actual!=ref).sum().item(),(actual.float()-ref.float()).abs().max().item())
        assert torch.equal(qsa[layer][rows].view(torch.int16),qsa[layer][dest].view(torch.int16))
    records.append(dict(iteration=iteration,count=count,raw_bytes=count*codec.raw_bytes,stored_bytes=sum(sizes),reference_bits_equal=True,lc_frame_equal=True,qsa_exact=True))
    print('PASS',records[-1],flush=True)
# Corrupt frame must raise instead of silently declaring restored.
wire[0,0]^=1
torch.cuda.synchronize()
try:codec.decode(wire,[(0,60)])
except RuntimeError:print('PASS corruption rejected',flush=True)
else:raise AssertionError('Corrupt frame accepted')
codec.close()
result=dict(candidate=True,success=True,cases=records,backend=codec.backend,corruption_rejected=True,time=time.time(),rank=a.rank,tp_size=a.tp_size,kv_head=codec.kv_head,levels=codec.precision.tolist(),wire_format=profile.wire_format)
(runtime/'LC67_CANDIDATE_VALIDATION.json').write_text(json.dumps(result,indent=2))
