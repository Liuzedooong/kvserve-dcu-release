"""Existing mixed INT4 wire encoded straight into arbitrary registered arena offsets."""
import torch
import triton
import triton.language as tl
from direct_int4_restore import DirectInt4Restore

@triton.jit
def _encode_into(arena,metadata,pairs,FIRST:tl.constexpr,FT:tl.constexpr,ST:tl.constexpr,GROUPS:tl.constexpr):
    work=tl.program_id(0);first=work<FIRST*FT
    part=tl.where(first,work//FT,FIRST+(work-FIRST*FT)//ST)
    tile=tl.where(first,work%FT,(work-FIRST*FT)%ST);entry=tl.program_id(1)
    m=metadata+part*6;base=tl.load(m);stride=tl.load(m+1);length=tl.load(m+2)
    code=tl.load(m+3);scaleoff=tl.load(m+4);mode=tl.load(m+5)
    row=tl.load(pairs+entry*2).to(tl.int64);dest=tl.load(pairs+entry*2+1).to(tl.int64)
    packet=arena.to(tl.int64)+dest;address=base+row*stride
    group=tile*GROUPS+tl.arange(0,GROUPS);lane=tl.arange(0,128)
    index=group[:,None]*128+lane[None,:]
    if mode==0:
        values=tl.load(address.to(tl.pointer_type(tl.bfloat16))+index,mask=index<length,other=0)
        tl.store((packet+code).to(tl.pointer_type(tl.bfloat16))+index,values,mask=index<length)
    else:
        if mode==2:x=tl.load(address.to(tl.pointer_type(tl.float32))+index,mask=index<length,other=0)
        else:x=tl.load(address.to(tl.pointer_type(tl.bfloat16))+index,mask=index<length,other=0).to(tl.float32)
        peak=tl.max(tl.abs(x),1);scale=tl.where(peak>0,peak/7.,1.)
        q=x/scale[:,None];q=tl.where(q<0,-tl.floor(-q+.5),tl.floor(q+.5))
        q=tl.minimum(7,tl.maximum(-7,q)).to(tl.int32)+8
        lo,hi=tl.split(tl.reshape(q,(GROUPS,64,2)))
        tl.store((packet+code).to(tl.pointer_type(tl.uint8))+group[:,None]*64+tl.arange(0,64)[None,:],
                 (lo|(hi<<4)).to(tl.uint8),mask=group[:,None]*128<length)
        tl.store((packet+scaleoff).to(tl.pointer_type(tl.float32))+group,scale,mask=group*128<length)

class HybridArenaEncoder:
    def __init__(self,codec,stream,kind):
        # Metadata is shared with the direct decoder; no packet/layout substitution.
        self.layout=DirectInt4Restore(codec,stream,kind);self.stream=stream
        self.payload_bytes=codec.payload_bytes;self.rows=self.layout.rows
        self.groups=int(__import__('os').environ.get('KVSERVE_ENCODE_GROUPS','8'))
        if self.groups not in (2,4,8):raise ValueError('Encoder groups must be 2,4,8')
        self.first_tiles=triton.cdiv(codec.native.tensors[0][0].numel(),128*self.groups)
        other=[t for _,ts,_,_,_ in codec.other.groups for t in ts]
        self.second_tiles=triton.cdiv(other[0][0].numel(),128*self.groups)
        self.work=self.layout.first_parts*self.first_tiles+len(other)*self.second_tiles
    def encode(self,arena,entries):
        # Reuse the descriptor ring with a direction-specific validated interpretation.
        if arena.dtype!=torch.uint8 or arena.device!=self.stream.device or not arena.is_contiguous():raise ValueError('Invalid encode arena')
        seen=set()
        intervals=[]
        for row,offset in entries:
            if type(row)!=int or type(offset)!=int or not 0<=row<self.rows or offset<0 or offset%4 or offset+self.payload_bytes>arena.numel():raise ValueError('Invalid encode destination')
            intervals.append((offset,offset+self.payload_bytes))
        intervals.sort()
        if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):raise ValueError('Overlapping encode destinations')
        for first in range(0,len(entries),8192):
            batch=entries[first:first+8192]
            pairs=self.layout.upload_pairs(batch)
            with torch.cuda.stream(self.stream):
                _encode_into[(self.work,len(batch))](arena,self.layout.metadata,pairs,self.layout.first_parts,
                    self.first_tiles,self.second_tiles,self.groups,num_warps=4,enable_fp_fusion=False)
        done=torch.cuda.Event();done.record(self.stream);return done

    def encode_gpu(self,arena,offsets,rows,positions=None):
        from device_pairs import upload_device_pairs
        if rows.deduplicated:raise ValueError('Restore-only row plan cannot encode')
        if arena.dtype!=torch.uint8 or arena.device!=self.stream.device or not arena.is_contiguous():raise ValueError('Invalid encode arena')
        if rows.limit>self.rows:raise ValueError('Device source row exceeds registered pool')
        if positions is None:positions=list(range(len(offsets)))
        spans=sorted((o,o+self.payload_bytes) for o in offsets)
        if any(o<0 or o%4 or end>arena.numel() for o,end in spans) or any(a[1]>b[0] for a,b in zip(spans,spans[1:])):raise ValueError('Invalid/overlapping encode offsets')
        pairs=upload_device_pairs(self.layout,list(zip(positions,offsets)),rows,0)
        with torch.cuda.stream(self.stream):
            _encode_into[(self.work,len(offsets))](arena,self.layout.metadata,pairs,self.layout.first_parts,
                self.first_tiles,self.second_tiles,self.groups,num_warps=4,enable_fp_fusion=False)
        done=torch.cuda.Event();done.record(self.stream);return done
