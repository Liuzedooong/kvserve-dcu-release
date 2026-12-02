"""Copy validated variable-size LC packets in one bounded GPU submission."""
import numpy as np
import torch
import triton
import triton.language as tl

@triton.jit
def _copy_packets(wire,arena,meta,STRIDE:tl.constexpr,BLOCK:tl.constexpr):
    entry=tl.program_id(1);at=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    slot=tl.load(meta+entry*3);offset=tl.load(meta+entry*3+1);length=tl.load(meta+entry*3+2)
    data=tl.load(wire+slot*STRIDE+at,mask=at<length,other=0)
    tl.store(arena+offset+at,data,mask=at<length)

class VariableHBMCopy:
    def __init__(self,stream,block=4096):
        if block not in (1024,4096,16384):raise ValueError('Unsupported copy tile')
        self.stream=stream;self.block=block;self.cursor=0
        self.host=[torch.empty((32,3),dtype=torch.int64,pin_memory=True) for _ in range(2)]
        with torch.cuda.stream(stream):self.device=[torch.empty((32,3),dtype=torch.int64,device=stream.device) for _ in range(2)]
        self.pending=[None,None]
    def copy(self,wire,arena,entries):
        if (wire.dtype!=torch.uint8 or arena.dtype!=torch.uint8 or wire.ndim!=2 or arena.ndim!=1
            or not wire.is_contiguous() or not arena.is_contiguous()
            or wire.device!=self.stream.device or arena.device!=wire.device):raise ValueError('Unregistered copy geometry')
        if not 1<=len(entries)<=32 or any(type(v)!=int for e in entries for v in e):raise ValueError('Invalid copy descriptors')
        spans=[]
        for slot,offset,length in entries:
            if not 0<=slot<wire.shape[0] or offset<0 or offset%4096 or not 0<length<=wire.shape[1] or offset>arena.numel()-length:raise ValueError('Out-of-range copy')
            spans.append((offset,offset+length))
        spans.sort()
        if any(a[1]>b[0] for a,b in zip(spans,spans[1:])):raise ValueError('Overlapping copy destinations')
        index=self.cursor%2;self.cursor+=1
        if self.pending[index] is not None:self.pending[index].synchronize()
        np.copyto(self.host[index][:len(entries)].numpy(),np.asarray(entries,dtype=np.int64))
        with torch.cuda.stream(self.stream):
            self.device[index][:len(entries)].copy_(self.host[index][:len(entries)],non_blocking=True)
            copied=torch.cuda.Event();copied.record(self.stream);self.pending[index]=copied
            _copy_packets[(triton.cdiv(max(e[2] for e in entries),self.block),len(entries))](wire,arena,self.device[index],wire.stride(0),self.block,num_warps=4)
            ready=torch.cuda.Event();ready.record(self.stream)
        return ready
