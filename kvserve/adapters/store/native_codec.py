"""Qwen3.8 adapter around the pinned upstream BF16 HIP encoder/C launch plan."""
import os
import torch
from codec import ObjectCodec
from paged_encode import FusedInt4Encoder
from paged_restore import PagedInt4Restore
import scnet_native_submit


class NativeBF16:
    def __init__(self, tensors, wire, stream, max_batch=8):
        self.tensors = list(tensors)
        self.stream = stream
        self.blocks = tensors[0].shape[0]
        self.page_bytes = tensors[0][0].nbytes
        assert all(t.dtype == torch.bfloat16 and t.is_contiguous()
                   and t.shape[0] == self.blocks and t[0].nbytes == self.page_bytes
                   and t.stride(0)*2 == self.page_bytes for t in tensors)
        self.templates = tuple((t.data_ptr(), self.page_bytes) for t in tensors)
        self.raw_bytes = len(tensors)*self.page_bytes
        self.payload_bytes = self.raw_bytes*17//64
        self.wire = wire
        self.encoder = FusedInt4Encoder(self.templates, self.blocks, wire, stream, max_batch,
                                       tensor_pages=tensors, wire_stride_bytes=wire.stride(0))
        self.encoder.warmup()
        self.vectors = tuple(tuple(base+b*size for base,size in self.templates) for b in range(self.blocks))
        self.lengths = tuple(n for _,n in self.templates)
        p = self.encoder.plans[1]
        self.plan = scnet_native_submit.make_plan(self.vectors, self.lengths, self.encoder,
            self.templates[0][0], self.page_bytes, self.blocks, max_batch,
            self.encoder.kernel.function, stream.cuda_stream, self.encoder.page_bases.data_ptr(),
            wire.data_ptr(), p.grid_x, len(tensors), p.block_threads, p.shared)
        host = torch.empty((8192,2), dtype=torch.int64, pin_memory=True)
        device = torch.empty_like(host, device=wire.device)
        self.restore = PagedInt4Restore(self.templates,self.blocks,self.encoder.page_bases,
                                       host,device,vectors=self.vectors)
        with torch.cuda.stream(stream):
            self.restore.warmup(wire,wire.stride(0))
        stream.synchronize()
        self.row_submit=os.environ.get('KVSERVE_FAST_ENCODE_ROWS','1')=='1'
        if self.row_submit and not hasattr(scnet_native_submit,'encode_rows'):
            raise RuntimeError('Rebuild the row-ID native submission module for this runtime')
        self.calls = 0
        self.decode_calls = 0

    def encode(self, rows):
        if self.row_submit:
            result=scnet_native_submit.encode_rows(self.plan,rows)
        else:
            addresses = [self.vectors[row] for row in rows]
            lengths = [self.lengths]*len(rows)
            result = scnet_native_submit.encode(self.plan,addresses,lengths,0,len(rows))
        if result is not None:
            raise RuntimeError('Native INT4 submission fell back or returned unexpected status')
        self.calls += 1

    def decode(self, entries):
        with torch.cuda.stream(self.stream):
            self.restore.restore(self.wire,self.wire.stride(0),entries,self.stream)
        self.decode_calls += 1

    def close(self):
        self.stream.synchronize()
        self.plan = None
        self.encoder.close()


class HybridCodec:
    def __init__(self, groups, stream, kind):
        self.kind = kind
        self.stream = stream
        self.wire_rows = 8 if kind == 'kv' else 5
        self.quant_tensors = groups[0][1] if kind == 'kv' else groups[1][1]
        self.native_bytes = sum(t[0].nbytes for t in self.quant_tensors)*17//64
        other = [groups[1]] if kind == 'kv' else [groups[0]]
        self.other = ObjectCodec(other,stream)
        self.other_bytes = self.other.payload_bytes
        self.raw_bytes = self.other.raw_bytes + sum(t[0].nbytes for t in self.quant_tensors)
        self.payload_bytes = self.other_bytes+self.native_bytes
        # Generic FP32 GDN keeps its own validated format. BF16 uses upstream native plans.
        if kind == 'kv':
            for _,_,_,_,meta in self.other.groups:
                with torch.cuda.stream(stream):
                    meta[3].add_(self.native_bytes)
        self.other.payload_bytes = self.payload_bytes
        self.native = None

    def bind(self, wire):
        if self.kind == 'kv':
            native_wire = wire[:8]
        else:
            # Extra row provides safe backing for this shifted, contiguous HIP plan view.
            native_wire = wire.flatten()[self.other_bytes:self.other_bytes+4*self.payload_bytes].view(4,self.payload_bytes)
        self.native = NativeBF16(self.quant_tensors,native_wire,self.stream,8 if self.kind=='kv' else 4)

    def encode(self, wire, rows):
        if self.native is None:
            raise RuntimeError('Codec was not bound')
        self.native.encode(rows)
        self.other.encode(wire,rows)

    def decode(self, wire, entries):
        self.native.decode(entries)
        self.other.decode(wire,entries)

    def close(self):
        self.native.close()

