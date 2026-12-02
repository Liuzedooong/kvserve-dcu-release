"""Qwen3.8 FULL adapter for original P0 HIP Hadamard/MixHQ and P1 BitPack4.

Real K=[page,1,64,256], V=[page,1,256,64]. The 256 features of
each true token are viewed as two 128-feature Hadamard blocks. MixHQ
statistics stay per true token (256 features); no padding or token mixing.
QSA is byte-exact. Recurrent-state policy belongs to the profile factory.
"""
import struct
import os
import torch
import triton
import triton.language as tl
from codec import ObjectCodec
from native_operators import p0_ops, p1_ops, run_pack, run_unpack


@triton.jit(do_not_specialize=['row'])
def _layout(bases, canonical, row, RESTORE:tl.constexpr):
    part=tl.program_id(1)
    tile=tl.program_id(0)
    token=tile//8*16+tl.arange(0,16)
    dim=tile%8*32+tl.arange(0,32)
    base=tl.load(bases+part)+tl.cast(row,tl.int64)*32768
    model=base.to(tl.pointer_type(tl.bfloat16))
    physical=tl.where(part%2==0,token[:,None]*256+dim[None,:],dim[None,:]*64+token[:,None])
    plain=canonical+part*16384+token[:,None]*256+dim[None,:]
    if RESTORE:tl.store(model+physical,tl.load(plain))
    else:tl.store(plain,tl.load(model+physical))


class ComposedKVCodec:
    wire_rows=8
    def __init__(self, groups, stream, hadamard):
        if len(groups)!=2:raise ValueError('FULL+QSA groups required')
        self.tensors=list(groups[0][1]);self.stream=stream;self.device=stream.device
        self.hadamard=bool(hadamard)
        if len(self.tensors)!=24:raise ValueError('12 FULL K/V pairs required')
        self.blocks=self.tensors[0].shape[0]
        for i,t in enumerate(self.tensors):
            expected=(self.blocks,1,64,256) if i%2==0 else (self.blocks,1,256,64)
            if tuple(t.shape)!=expected or t.dtype!=torch.bfloat16 or not t.is_contiguous():
                raise ValueError(f'Unsupported Qwen FULL geometry {i}: {t.shape}/{t.stride()}')
        self.p0=p0_ops();p1_ops()
        self.count=24*16384
        self.frame_bytes=16+self.count//2
        self.meta_bytes=12*128*2
        self.core_bytes=64+self.frame_bytes+2*self.meta_bytes
        self.other=ObjectCodec([groups[1]],stream)
        self.payload_bytes=self.core_bytes+self.other.payload_bytes
        self.raw_bytes=786432+self.other.raw_bytes
        self.other.payload_bytes=self.payload_bytes
        with torch.cuda.stream(stream):
            self.other.groups[0][4][3].add_(self.core_bytes)
            self.bases=torch.tensor([t.data_ptr() for t in self.tensors],dtype=torch.int64,device=self.device)
            self.canonical=torch.empty((12,128,2,128),dtype=torch.bfloat16,device=self.device)
            self.transformed=torch.empty_like(self.canonical)
            self.dequantized=torch.empty_like(self.canonical)
            self.codes=torch.empty(self.canonical.shape,dtype=torch.uint8,device=self.device)
            self.minimum=torch.empty((12,128),dtype=torch.bfloat16,device=self.device)
            self.scale=torch.empty_like(self.minimum)
            self.maximum=torch.empty_like(self.minimum)
            self.work=torch.empty_like(self.minimum)
            self.signs=torch.ones((1,1,2,128),dtype=torch.bfloat16,device=self.device)
            self.header_bytes=struct.pack('<8s14I',b'Q38KV3\0\0',3,4 if hadamard else 3,
                12,64,1,256,256,128,15,self.count,self.frame_bytes,self.meta_bytes,self.payload_bytes,self.raw_bytes)
            self.header=torch.tensor(list(self.header_bytes),dtype=torch.uint8,device=self.device)
        self.expected_p1_header=struct.pack('<IB3xQ',0x0150424b,4,self.count)
        self.batch_headers=os.environ.get('KVSERVE_BATCH_HEADERS')=='1'
        if self.batch_headers:
            self.check_gpu=torch.empty((8,80),dtype=torch.uint8,device=self.device)
            self.check_host=torch.empty((8,80),dtype=torch.uint8,pin_memory=True)
            self.check_done=torch.cuda.Event()
        self.native=None
        self.calls=0
        self.stats=dict(layout_gather=0,layout_scatter=0,hadamard=0,mixhq_quantize=0,
                        mixhq_dequantize=0,bitpack=0,bitunpack=0)
        self.backend='P0_HIP_hadamard_mixhq15_token256_P1_HIP_bitpack4' if hadamard else 'P0_HIP_mixhq15_token256_P1_HIP_bitpack4'
        self.fused=None
        if os.environ.get('KVSERVE_FUSED_COMPOSED','1')=='1':
            from fused_composed import FusedComposed
            self.fused=FusedComposed(self)
            self.backend='fused_paged_Hadamard_MixHQ15_BitPack4_byte_compatible'

    def bind(self,wire):
        if wire.shape!=(8,self.payload_bytes) or not wire.is_contiguous():
            raise ValueError('Composed wire geometry mismatch')
        self.wire=wire
        if self.fused is not None:self.fused.prepare_graphs(wire)

    def encode(self,wire,rows):
        if not 1<=len(rows)<=8 or any(type(r)!=int or not 0<=r<self.blocks for r in rows):
            raise ValueError('Invalid source rows')
        if self.fused is not None:
            self.fused.encode(wire,rows)
            self.calls+=1
            return
        with torch.cuda.stream(self.stream):
            for slot,row in enumerate(rows):
                _layout[(32,24)](self.bases,self.canonical,row,False,num_warps=4)
                self.stats['layout_gather']+=1
                if self.hadamard:
                    self.p0.kvserve_signed_hadamard_out(self.canonical,self.signs,self.transformed)
                    self.stats['hadamard']+=1
                else:self.transformed.copy_(self.canonical)
                # The original HIP quantizer allows at most 1024 token rows per call.
                for first,last in ((0,8),(8,12)):
                    self.p0.mixhq_quantize_out(self.transformed[first:last],self.codes[first:last],
                        self.minimum[first:last],self.scale[first:last],self.maximum[first:last],
                        self.work[first:last],False,15)
                    self.stats['mixhq_quantize']+=1
                target=wire[slot]
                target[:64].copy_(self.header)
                run_pack(self.codes.flatten(),target[64:64+self.frame_bytes],self.count,self.stream)
                self.stats['bitpack']+=1
                off=64+self.frame_bytes
                target[off:off+self.meta_bytes].copy_(self.minimum.flatten().view(torch.uint8))
                target[off+self.meta_bytes:self.core_bytes].copy_(self.scale.flatten().view(torch.uint8))
            self.other.encode(wire,rows)
        self.calls+=1

    def decode(self,wire,entries):
        if not entries:return
        if any(type(s)!=int or type(r)!=int or not 0<=s<8 or not 0<=r<self.blocks for s,r in entries):
            raise ValueError('Invalid composed destinations')
        with torch.cuda.stream(self.stream):
            slots=sorted({s for s,_ in entries})
            if self.batch_headers:
                count=max(slots)+1
                self.check_gpu[:count].copy_(wire[:count,:80])
                self.check_host[:count].copy_(self.check_gpu[:count],non_blocking=True)
                self.check_done.record(self.stream);self.check_done.synchronize()
                prefixes=bytes(self.check_host[:count].flatten().tolist())
            for slot in slots:
                prefix=prefixes[slot*80:(slot+1)*80] if self.batch_headers else bytes(wire[slot,:80].cpu().tolist())
                if prefix[:64]!=self.header_bytes or prefix[64:]!=self.expected_p1_header:
                    raise ValueError('Qwen wire header/profile/geometry mismatch')
            if self.fused is not None:
                self.fused.decode(wire,entries)
                return
            for slot,row in entries:
                target=wire[slot]
                run_unpack(target[64:64+self.frame_bytes],self.codes.flatten(),self.count,self.stream)
                self.stats['bitunpack']+=1
                off=64+self.frame_bytes
                self.minimum.flatten().view(torch.uint8).copy_(target[off:off+self.meta_bytes])
                self.scale.flatten().view(torch.uint8).copy_(target[off+self.meta_bytes:self.core_bytes])
                for first,last in ((0,8),(8,12)):
                    self.p0.mixhq_dequantize_out(self.codes[first:last],self.minimum[first:last],
                        self.scale[first:last],False,self.dequantized[first:last])
                    self.stats['mixhq_dequantize']+=1
                if self.hadamard:
                    self.p0.kvserve_inverse_signed_hadamard_out(self.dequantized,self.signs,self.canonical)
                    self.stats['hadamard']+=1
                else:self.canonical.copy_(self.dequantized)
                _layout[(32,24)](self.bases,self.canonical,row,True,num_warps=4)
                self.stats['layout_scatter']+=1
            self.other.decode(wire,entries)

    def validate_host(self,host,entries):
        expected=self.header_bytes+self.expected_p1_header
        for slot in {s for s,_ in entries}:
            if bytes(host[slot,:80].numpy())!=expected:raise ValueError('Qwen host packet header/profile/geometry mismatch')

    def _decode_host_checked(self,wire,entries):
        # Called only by EventCodec.decode_host, which owns the validated H2D copy.
        if self.fused is None:
            # Legacy fallback retains its original validator and exact behavior.
            return self.decode(wire,entries)
        self.fused.decode(wire,entries)

    def close(self):self.stream.synchronize()
