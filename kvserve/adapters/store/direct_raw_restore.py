"""Byte-exact ObjectCodec restore from bounded double-buffered receive arenas.

The RAW wire format and original Triton byte-copy kernel are unchanged. This
adapter removes EventCodec's single bound staging-wire requirement only for
the internal SSD receive path; all physical model rows remain registered.
"""
import torch


class DirectRawRestore:
    def __init__(self,owner,stream):
        self.owner=owner;self.inner=owner.inner;self.stream=stream
        self.payload_bytes=owner.payload_bytes
        if any(quant for _,_,quant,_,_ in self.inner.groups):
            raise ValueError('Direct RAW requires only exact-copy components')

    def restore(self,arena,entries):
        if (arena.dtype!=torch.uint8 or not arena.is_cuda
                or arena.device!=self.stream.device or not arena.is_contiguous()):
            raise ValueError('Invalid RAW receive arena')
        unique={}
        for offset,row in entries:
            if (type(offset)!=int or type(row)!=int or offset<0
                    or offset%self.payload_bytes or offset+self.payload_bytes>arena.numel()
                    or not 0<=row<self.owner.row_count):
                raise ValueError('Invalid registered RAW source/target')
            if row in unique and unique[row]!=offset:
                raise ValueError('Conflicting RAW destinations')
            unique[row]=offset
        if len(unique)>8192:raise ValueError('RAW restore descriptor capacity exceeded')
        # ObjectCodec.decode accepts an arena pointer; it uploads descriptors
        # on this stream and retains its existing host-buffer completion fence.
        # The outer SSD pipeline fences arena reuse with its decode event.
        self.inner.decode(arena,[(offset//self.payload_bytes,row) for row,offset in unique.items()])
        done=torch.cuda.Event();done.record(self.stream)
        return done
