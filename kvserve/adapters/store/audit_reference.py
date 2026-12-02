"""Audit-only independent CPU decode against actual restored model cache rows."""
import torch

def decode_group(packet,code_offset,scale_offset,dtype,count=128):
    packed=packet[code_offset:code_offset+count//2]
    code=torch.stack((packed&15,packed>>4),dim=-1).reshape(-1).float()-8
    scale=packet[scale_offset:scale_offset+4].view(torch.float32)[0]
    return (code*scale).to(dtype)

def hadamard_cpu(x):
    x=x.clone().to(torch.bfloat16)
    for step in (1,2,4,8,16,32,64):
        pair=x.reshape(-1,128//(2*step),2,step).float()
        a=pair[:,:,0,:];b=pair[:,:,1,:]
        x=torch.stack((a+b,a-b),dim=2).to(torch.bfloat16).reshape(x.shape)
    return (x.float()*0.08838834764831845).to(torch.bfloat16)


def verify_model_profile(codec,wire,entries,kind):
    if not entries:return dict(samples=0,segments=0)
    slot,row=entries[0]
    inner=codec.inner
    packet=wire[slot].cpu()
    samples=0;segments=0
    if hasattr(inner,'parts'):
        for i,(t,quant,off,size) in enumerate(inner.parts):
            n=t[row].numel();count=min(n,128)
            if quant:
                q=packet[off:off+count].view(torch.int8).float()
                scale=packet[off+n:off+n+4].view(torch.float32)[0]
                expected=(q*scale).to(t.dtype)
            else:expected=packet[off:off+count*t.element_size()].view(t.dtype)
            actual=t[row].flatten()[:count].cpu()
            if not torch.equal(expected,actual):raise RuntimeError(f'Actual model INT8 CPU mismatch {i}')
            samples+=count;segments+=1
        return dict(samples=samples,segments=segments,source_slot=slot,target_row=row,cpu_matches=True)
    if hasattr(inner,'frame_bytes'):
        packed=packet[80:64+inner.frame_bytes]
        q=torch.stack((packed&15,packed>>4),dim=-1).reshape(12,128,256)
        off=64+inner.frame_bytes
        lo=packet[off:off+inner.meta_bytes].view(torch.bfloat16).reshape(12,128,1)
        scale=packet[off+inner.meta_bytes:inner.core_bytes].view(torch.bfloat16).reshape(12,128,1)
        expect=((q.float()*scale.float()).to(torch.bfloat16).float()+lo.float()).to(torch.bfloat16)
        if inner.hadamard:expect=hadamard_cpu(expect.reshape(12,128,2,128))
        expect=expect.reshape(12,2,64,256)
        for i,t in enumerate(inner.tensors):
            values=expect[i//2,i%2]
            if i%2:values=values.t()
            if not torch.equal(values.flatten()[:128],t[row].flatten()[:128].cpu()):
                raise RuntimeError(f'Actual model MixHQ CPU mismatch {i}')
            samples+=128;segments+=1
    # The portable subgroup is QSA byte-copy for KV, FP32 temporal for state.
    for dtype,tensors,quant,lengths,meta in inner.other.groups:
        code_offsets=meta[3].cpu().tolist();scale_offsets=meta[4].cpu().tolist()
        for i,t in enumerate(tensors):
            n=min(128,t[row].numel())
            if quant:expected=decode_group(packet,code_offsets[i],scale_offsets[i],dtype,n)
            else:
                off=code_offsets[i]
                expected=packet[off:off+n*t.element_size()].view(dtype)
            actual=t[row].flatten()[:n].cpu()
            if not torch.equal(expected,actual):raise RuntimeError(f'Actual model {kind} portable component CPU mismatch {i}')
            segments+=1;samples+=n
    native=inner.native
    if native is None:
        return dict(samples=samples,segments=segments,source_slot=slot,target_row=row,cpu_matches=True)
    off=0 if kind=='kv' else inner.other_bytes
    codes_bytes=native.raw_bytes//4
    preceding_codes=preceding_scales=0
    for i,t in enumerate(native.tensors):
        n=t[row].numel()
        expected=decode_group(packet,off+preceding_codes,off+codes_bytes+preceding_scales,t.dtype)
        actual=t[row].flatten()[:128].cpu()
        if not torch.equal(expected,actual):raise RuntimeError(f'Actual model {kind} native component CPU mismatch {i}')
        preceding_codes+=n//2;preceding_scales+=n//128*4
        segments+=1;samples+=128
    return dict(samples=samples,segments=segments,source_slot=slot,target_row=row,cpu_matches=True)
