"""Direct same-format MixHQ arena encoding/restoration with one batch header verdict."""
import torch
import triton
import triton.language as tl
from contextlib import nullcontext
from fused_composed import _encode_mix,_decode_mix

@triton.jit
def _check_headers(arena,pairs,expected,bad):
    entry=tl.program_id(0);byte=tl.arange(0,128)
    source=tl.load(pairs+entry*2).to(tl.int64)
    actual=tl.load(arena+source+byte,mask=byte<80,other=0)
    want=tl.load(expected+byte,mask=byte<80,other=0)
    if tl.sum(((actual!=want)&(byte<80)).to(tl.int32),0)>0:tl.atomic_max(bad,1)

class ComposedArena:
    def __init__(self,codec,stream):
        if codec.fused is None:raise ValueError('Fused composed backend required')
        self.codec=codec;self.stream=stream;self.payload_bytes=codec.payload_bytes;self.rows=codec.blocks
        self.host=[torch.empty((8192,2),dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self.device=[torch.empty((8192,2),dtype=torch.int64,device=stream.device) for _ in range(2)]
        self.events=[torch.cuda.Event(),torch.cuda.Event()];self.pending=[False,False];self.cursor=0
        self.bad=torch.empty(1,dtype=torch.int32,device=stream.device);self.host_bad=torch.empty(1,dtype=torch.int32,pin_memory=True)
        self.layers={}
        self.timings=None
    def configure_layers(self,ids):
        if len(ids)!=12:raise ValueError('MixHQ requires 12 FULL layer mappings')
        self.layers={global_id:i for i,global_id in enumerate(ids)}
    def upload_pairs(self,entries):
        at=self.cursor%2;self.cursor+=1
        if len(entries)>8192:raise ValueError('Arena descriptor batch too large')
        if self.pending[at]:self.events[at].synchronize()
        self.host[at][:len(entries)].numpy()[:]=entries
        with torch.cuda.stream(self.stream):
            self.device[at][:len(entries)].copy_(self.host[at][:len(entries)],non_blocking=True);self.events[at].record(self.stream)
        self.pending[at]=True
        return self.device[at]
    def _arena(self,arena):
        if arena.dtype!=torch.uint8 or arena.device!=self.stream.device or not arena.is_contiguous():raise ValueError('Invalid MixHQ arena')
    def encode(self,arena,entries):
        self._arena(arena);intervals=[]
        for row,offset in entries:
            if type(row)!=int or type(offset)!=int or not 0<=row<self.rows or offset<0 or offset%4 or offset+self.payload_bytes>arena.numel():raise ValueError('Invalid MixHQ encode destination')
            intervals.append((offset,offset+self.payload_bytes))
        intervals.sort()
        if any(a[1]>b[0] for a,b in zip(intervals,intervals[1:])):raise ValueError('Overlapping MixHQ destinations')
        c=self.codec
        for first in range(0,len(entries),8192):
            batch=entries[first:first+8192];pairs=self.upload_pairs(batch)
            with torch.cuda.stream(self.stream):
                _encode_mix[(1632,len(batch))](c.bases,c.fused.qsa,arena,pairs,c.fused.header,c.payload_bytes,c.frame_bytes,c.meta_bytes,c.core_bytes,c.hadamard,True,num_warps=4,enable_fp_fusion=False)
        done=torch.cuda.Event();done.record(self.stream);return done
    def validate(self,arena,entries):
        self._arena(arena);unique={}
        for source,row in entries:
            if type(source)!=int or type(row)!=int or source<0 or source%4 or source+self.payload_bytes>arena.numel() or not 0<=row<self.rows:raise ValueError('Invalid MixHQ source/target')
            if row in unique and unique[row]!=source:raise ValueError('Conflicting MixHQ targets')
            unique[row]=source
        entries=[(source,row) for row,source in unique.items()]
        with torch.cuda.stream(self.stream):self.bad.zero_()
        # All headers are checked before any model write, including later descriptor chunks.
        for first in range(0,len(entries),8192):
            batch=entries[first:first+8192];pairs=self.upload_pairs(batch)
            with torch.cuda.stream(self.stream):_check_headers[(len(batch),)](arena,pairs,self.codec.fused.header,self.bad,num_warps=1)
        with torch.cuda.stream(self.stream):self.host_bad.copy_(self.bad,non_blocking=True)
        done=torch.cuda.Event();done.record(self.stream);done.synchronize()
        if int(self.host_bad[0]):raise ValueError('MixHQ arena header/profile/geometry mismatch')
        return entries
    def launch_pairs(self,arena,pairs,count,layer=None):
        c=self.codec;ordinal=-1 if layer is None else self.layers[layer]
        with torch.cuda.stream(self.stream):
            _decode_mix[(1632 if ordinal<0 else 136,count)](c.bases,c.fused.qsa,arena,pairs,c.payload_bytes,c.frame_bytes,c.meta_bytes,c.core_bytes,c.hadamard,True,ordinal,num_warps=4,enable_fp_fusion=False)
    def restore(self,arena,entries):
        entries=self.validate(arena,entries)
        for first in range(0,len(entries),8192):
            batch=entries[first:first+8192];pairs=self.upload_pairs(batch);self.launch_pairs(arena,pairs,len(batch))
        done=torch.cuda.Event();done.record(self.stream);return done

    def restore_host(self,wire,host,entries,copy_stream):
        """Validate on the CPU where SSD bytes already reside, then own their H2D."""
        self._arena(wire)
        if (host.is_cuda or not host.is_pinned() or host.dtype!=torch.uint8 or host.ndim!=2
                or host.shape[1]!=self.payload_bytes or host.shape[0]*self.payload_bytes>wire.numel()):raise ValueError('Invalid pinned MixHQ packet batch')
        unique={}
        for slot,row in entries:
            if type(slot)!=int or type(row)!=int or not 0<=slot<host.shape[0] or not 0<=row<self.rows:raise ValueError('Invalid MixHQ host target')
            if row in unique and unique[row]!=slot:raise ValueError('Conflicting MixHQ host targets')
            unique[row]=slot
        entries=[(slot,row) for row,slot in unique.items()]
        self.codec.validate_host(host,entries)
        with torch.cuda.stream(copy_stream):
            span=self.timings.span('H2D',copy_stream,object_kind='kv',objects=host.shape[0]) if self.timings else nullcontext()
            with span:
                from pitched_copy import copy_packet_ranges
                copied=copy_packet_ranges(wire,host,copy_stream)
        self.stream.wait_event(copied)
        span=self.timings.span('restore_staging',self.stream,object_kind='kv',objects=host.shape[0]) if self.timings else nullcontext()
        with span:
            pairs=self.upload_pairs([(slot*self.payload_bytes,row) for slot,row in entries])
            self.launch_pairs(wire,pairs,len(entries))
        done=torch.cuda.Event();done.record(self.stream);return copied,done

    def prepare_gpu(self,arena,offsets,rows,positions=None,check_headers=True):
        from device_pairs import upload_device_pairs
        self._arena(arena)
        if rows.limit>self.rows:raise ValueError('Device rows exceed registered MixHQ pool')
        if any(type(o)!=int or o<0 or o%4 or o+self.payload_bytes>arena.numel() for o in offsets):raise ValueError('Invalid MixHQ source offset')
        if positions is None:positions=list(range(len(offsets)))
        pairs=upload_device_pairs(self,list(zip(offsets,positions)),rows,1)
        if check_headers and offsets:
            with torch.cuda.stream(self.stream):
                self.bad.zero_();_check_headers[(len(offsets),)](arena,pairs,self.codec.fused.header,self.bad,num_warps=1)
                self.host_bad.copy_(self.bad,non_blocking=True)
            ready=torch.cuda.Event();ready.record(self.stream);ready.synchronize()
            if int(self.host_bad[0]):raise ValueError('Invalid MixHQ GPU-row packet header')
        return pairs

    def encode_gpu(self,arena,offsets,rows,positions=None):
        from device_pairs import upload_device_pairs
        if rows.deduplicated:raise ValueError('Restore-only row plan cannot encode')
        self._arena(arena)
        if rows.limit>self.rows:raise ValueError('Device source rows exceed MixHQ pool')
        spans=sorted((o,o+self.payload_bytes) for o in offsets)
        if any(o<0 or o%4 or end>arena.numel() for o,end in spans) or any(a[1]>b[0] for a,b in zip(spans,spans[1:])):raise ValueError('Invalid MixHQ encode offsets')
        if positions is None:positions=list(range(len(offsets)))
        pairs=upload_device_pairs(self,list(zip(positions,offsets)),rows,0);c=self.codec
        with torch.cuda.stream(self.stream):
            _encode_mix[(1632,len(offsets))](c.bases,c.fused.qsa,arena,pairs,c.fused.header,c.payload_bytes,c.frame_bytes,c.meta_bytes,c.core_bytes,c.hadamard,True,num_warps=4,enable_fp_fusion=False)
        done=torch.cuda.Event();done.record(self.stream);return done
