"""Read independent physical tensors and restore them directly, without a BF16 gather."""
import torch
import triton
import triton.language as tl


@triton.jit
def _encode(bases, lengths, strides, codes_off, scales_off, wire, source_rows,
            ROW_BYTES:tl.constexpr, MAX_GROUPS:tl.constexpr, KIND:tl.constexpr):
    part = tl.program_id(1)
    slot = tl.program_id(2)
    row = tl.load(source_rows+slot).to(tl.int64)
    group = tl.program_id(0)*4+tl.arange(0,4)
    lane = tl.arange(0,128)
    count = tl.load(lengths+part)
    base = tl.load(bases+part)+row*tl.load(strides+part)
    if KIND == 4:
        src = base.to(tl.pointer_type(tl.float32))
    else:
        src = base.to(tl.pointer_type(tl.bfloat16))
    x = tl.load(src+group[:,None]*128+lane[None,:],
                mask=group[:,None]*128+lane[None,:]<count,other=0).to(tl.float32)
    peak = tl.max(tl.abs(x),1)
    scale = tl.where(peak>0,peak/7.,1.)
    q=x/scale[:,None]
    q=tl.where(q<0,-tl.floor(-q+.5),tl.floor(q+.5))
    q=tl.minimum(7,tl.maximum(-7,q)).to(tl.int32)+8
    lo,hi=tl.split(tl.reshape(q,(4,64,2)))
    cb=wire.to(tl.int64)+slot*ROW_BYTES+tl.load(codes_off+part)
    sb=wire.to(tl.int64)+slot*ROW_BYTES+tl.load(scales_off+part)
    tl.store(cb.to(tl.pointer_type(tl.uint8))+group[:,None]*64+tl.arange(0,64)[None,:],
             (lo|(hi<<4)).to(tl.uint8),mask=group[:,None]*128<count)
    tl.store(sb.to(tl.pointer_type(tl.float32))+group,scale,mask=group*128<count)


@triton.jit
def _decode(bases,lengths,strides,codes_off,scales_off,wire,pairs,
            ROW_BYTES:tl.constexpr,KIND:tl.constexpr,TILE:tl.constexpr):
    part=tl.program_id(1)
    entry=tl.program_id(2)
    source=tl.load(pairs+entry*2).to(tl.int64)
    target=tl.load(pairs+entry*2+1).to(tl.int64)
    if target>=0:
        count=tl.load(lengths+part)
        i=tl.program_id(0)*TILE+tl.arange(0,TILE)
        addr=wire.to(tl.int64)+source*ROW_BYTES
        packed=tl.load((addr+tl.load(codes_off+part)).to(tl.pointer_type(tl.uint8))+i,
                       mask=i<count//2,other=0).to(tl.int32)
        scales=(addr+tl.load(scales_off+part)).to(tl.pointer_type(tl.float32))
        scale=tl.load(scales+i//64,mask=i<count//2,other=1.)
        values=tl.interleave(((packed&15)-8).to(tl.float32)*scale,
                            ((packed>>4)-8).to(tl.float32)*scale)
        offset=tl.program_id(0)*(2*TILE)+tl.arange(0,2*TILE)
        base=tl.load(bases+part)+target*tl.load(strides+part)
        if KIND==4:
            dst=base.to(tl.pointer_type(tl.float32))
        else:
            dst=base.to(tl.pointer_type(tl.bfloat16))
        tl.store(dst+offset,values,mask=offset<count)


@triton.jit
def _exact(bases,lengths,strides,offsets,wire,pairs,ROW_BYTES:tl.constexpr,
           RESTORE:tl.constexpr,TILE:tl.constexpr):
    part=tl.program_id(1)
    entry=tl.program_id(2)
    source=tl.load(pairs+entry*2).to(tl.int64)
    target=tl.load(pairs+entry*2+1).to(tl.int64)
    if target>=0:
        count=tl.load(lengths+part)
        index=tl.program_id(0)*TILE+tl.arange(0,TILE)
        base=tl.load(bases+part)+target*tl.load(strides+part)
        packet=wire.to(tl.int64)+source*ROW_BYTES+tl.load(offsets+part)
        model=base.to(tl.pointer_type(tl.uint8))
        data=packet.to(tl.pointer_type(tl.uint8))
        if RESTORE:
            tl.store(model+index,tl.load(data+index,mask=index<count,other=0),mask=index<count)
        else:
            tl.store(data+index,tl.load(model+index,mask=index<count,other=0),mask=index<count)


class ObjectCodec:
    def __init__(self, groups, stream):
        self.groups=[]
        self.stream=stream
        self.device=stream.device
        offset=0
        self.raw_bytes=sum(t[0].nbytes for dtype,tensors,quant in groups for t in tensors)
        for dtype,tensors,quant in groups:
            if any(t.dtype!=dtype or not t.is_cuda or not t.is_contiguous() for t in tensors):
                raise ValueError("Model tensor geometry is unsupported")
            n=[t[0].numel() if quant else t[0].nbytes for t in tensors]
            if quant and (dtype not in (torch.bfloat16,torch.float32) or any(x%128 for x in n)):
                raise ValueError("INT4 group geometry is unsupported")
            codes=[]
            scales=[]
            for length in n:
                codes.append(offset)
                if quant:
                    offset+=length//2
                    scales.append(offset)
                    offset+=length//128*4
                else:
                    offset+=length
                    scales.append(0)
            with torch.cuda.stream(stream):
                metadata=[torch.tensor(x,dtype=torch.int64,device=self.device) for x in (
                    [t.data_ptr() for t in tensors],n,
                    [t.stride(0)*t.element_size() for t in tensors],codes,scales)]
            self.groups.append((dtype,tensors,quant,n,metadata))
        self.payload_bytes=offset
        self.rows=torch.empty(8,dtype=torch.int64,device=self.device)
        self.host_rows=torch.empty_like(self.rows,device="cpu",pin_memory=True)
        self.pairs=torch.empty((8192,2),dtype=torch.int64,device=self.device)
        self.host_pairs=torch.empty_like(self.pairs,device="cpu",pin_memory=True)
        self._encode_done=torch.cuda.Event();self._decode_done=torch.cuda.Event()
        self._encode_pending=False;self._decode_pending=False

    def encode(self, wire, rows):
        count=len(rows)
        if not 1<=count<=8:raise ValueError('Encode batch exceeds workspace')
        if self._encode_pending:self._encode_done.synchronize()
        if self._decode_pending:self._decode_done.synchronize()
        self.host_rows[:count].numpy()[:]=rows
        self.host_pairs[:count].numpy()[:]=list(enumerate(rows))
        with torch.cuda.stream(self.stream):
            self.rows[:count].copy_(self.host_rows[:count],non_blocking=True)
            self.pairs[:count].copy_(self.host_pairs[:count],non_blocking=True)
            self._encode_done.record(self.stream);self._encode_pending=True
            for dtype,tensors,quant,n,meta in self.groups:
                bases,lengths,strides,codes,scales=meta
                if quant:
                    groups=triton.cdiv(max(n),128)
                    _encode[(triton.cdiv(groups,4),len(tensors),count)](
                        bases,lengths,strides,codes,scales,wire,self.rows,
                        self.payload_bytes,groups,dtype.itemsize,num_warps=4)
                else:
                    _exact[(triton.cdiv(max(n),1024),len(tensors),count)](
                        bases,lengths,strides,codes,wire,self.pairs,self.payload_bytes,False,1024,num_warps=4)

    def decode(self, wire, entries):
        if len(entries)>8192:
            raise ValueError("Restore exceeds descriptor capacity")
        count=len(entries)
        if not count:
            return
        if self._encode_pending:self._encode_done.synchronize()
        if self._decode_pending:self._decode_done.synchronize()
        self.host_pairs[:count].numpy()[:]=entries
        with torch.cuda.stream(self.stream):
            self.pairs[:count].copy_(self.host_pairs[:count],non_blocking=True)
            self._decode_done.record(self.stream);self._decode_pending=True
            for dtype,tensors,quant,n,meta in self.groups:
                bases,lengths,strides,codes,scales=meta
                if quant:
                    _decode[(triton.cdiv(max(n)//2,1024),len(tensors),count)](
                        bases,lengths,strides,codes,scales,wire,self.pairs,
                        self.payload_bytes,dtype.itemsize,1024,num_warps=4)
                else:
                    _exact[(triton.cdiv(max(n),1024),len(tensors),count)](
                        bases,lengths,strides,codes,wire,self.pairs,self.payload_bytes,True,1024,num_warps=4)
