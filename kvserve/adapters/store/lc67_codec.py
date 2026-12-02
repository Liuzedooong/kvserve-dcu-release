"""LC67 operators adapted to 12 FULL layers and independent Mooncake page objects.

K keeps 256-token channel statistics; V keeps per-token D256 statistics.
Unlike the previous BitPack profile this uses the LC1663/restore70 codec.
K and V are encoded directly from FP8 E5M2 model pages.
QSA remains byte exact; recurrent states are handled by the existing INT4 codec.
"""
import ctypes as C
import os
from pathlib import Path
import torch
import numpy as np
from lc67_control import LC67Control
from qwen_mixhq_profile import FULL_LAYERS, levels_for_head, sign_seed

CAPACITY=457856
FRAME_OFFSET=64576
LAYERS=list(FULL_LAYERS)
P=C.c_void_p;I=C.c_int

def bind(library,name,args):
    f=getattr(library,name);f.argtypes=args;f.restype=I;return f
def call(f,*args):
    rc=f(*args)
    if rc:raise RuntimeError((f.__name__,rc))

class LC67Codec:
    wire_rows=32
    payload_bytes=CAPACITY
    native=None
    fused=None
    backend='LC67_FP8_E5M2_parallel_LC1663_fused_writeback'
    synchronous_encoded_lengths=True
    # A coherent CPU length notification is not the external transport fence.
    # Preserve an explicit producer-stream completion before Mooncake consumes
    # GPU packet pointers, even though the lengths themselves are ready.
    transport_requires_stream_fence=True
    restore_returns_completion=True
    def __init__(self,groups,stream,*,kv_head):
        self.kv_head=kv_head
        self.levels=levels_for_head(LAYERS,kv_head)
        self.stream=stream;self.device=stream.device;self.calls=0;self.decode_calls=0
        self.tensors=list(groups[0][1]);self.qsa_tensors=list(groups[1][1])
        if len(self.tensors)!=24 or len(self.qsa_tensors)!=12:raise ValueError('Requires 12 FULL and 12 QSA tensors')
        self.blocks=self.tensors[0].shape[0]
        for i,t in enumerate(self.tensors):
            shape=(self.blocks,1,64,256) if i%2==0 else (self.blocks,1,256,64)
            if tuple(t.shape)!=shape or t.dtype!=torch.uint8 or not t.is_contiguous():raise ValueError('Unsupported FULL layout')
        if any(t[0].nbytes!=4096 or not t.is_contiguous() for t in self.qsa_tensors):raise ValueError('Unsupported QSA layout')
        root=Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])
        self.raw_bytes=sum(t[0].nbytes for t in self.tensors+self.qsa_tensors)
        pack_lib=C.CDLL(str(root/'libqwen-fused-page-base.so'))
        self.encode_lib=C.CDLL(str(root/'liblc67-encode.so'))
        self.restore_lib=C.CDLL(str(root/'liblc67-restore.so'))
        control_lib=C.CDLL(str(root/'liblc67-control.so'))
        self.pack=bind(pack_lib,'qwen_pack',[P]*8+[I]*4+[P])
        self.encode_side=bind(self.encode_lib,'lc67_encode_side',[P]*4+[I,I,I,P])
        self.finish_packet=bind(self.encode_lib,'lc67_finish_packet',[P]*10+[I,I,P])
        self.restore_fn=bind(self.restore_lib,'lc67_restore',[P]*7+[I,P])
        self.resident_fn=bind(self.restore_lib,'lc67_restore_resident',[P]*8+[I,P])
        self.fuse_qsa=os.environ.get('KVSERVE_LC_FUSE_QSA','0')=='1'
        self.layer_fn=self.bind_layer_restore(self.fuse_qsa)
        self.layer_generation=0
        self.layer_entry_chunk=int(os.environ.get('KVSERVE_LC_ENTRY_CHUNK','0'))
        if self.layer_entry_chunk not in (0,32,64,128,256,512,1024):raise ValueError('Unsupported LC restore entry chunk')
        self.vector_descriptors=os.environ.get('KVSERVE_LC_VECTOR_DESCRIPTORS','0')=='1'
        with torch.cuda.stream(stream):
            self.bases=torch.tensor([t.data_ptr() for t in self.tensors],dtype=torch.int64,device=self.device)
            self.side_bases=[self.bases[side::2].contiguous() for side in (0,1)]
            self.fp8_bf16=(torch.arange(256,dtype=torch.int16,device=self.device).to(torch.uint8)
                           .view(torch.float8_e5m2).to(torch.bfloat16))
            limit=torch.finfo(torch.float8_e5m2).max
            self.bf16_fp8=(torch.arange(65536,dtype=torch.int32,device=self.device).to(torch.int16)
                           .view(torch.bfloat16).clamp(-limit,limit).to(torch.float8_e5m2).view(torch.uint8))
            self.qsa=torch.tensor([t.data_ptr() for t in self.qsa_tensors],dtype=torch.int64,device=self.device)
            signs=torch.stack([torch.randint(0,2,(256,),generator=torch.Generator().manual_seed(sign_seed(l,kv_head)),dtype=torch.int8) for l in LAYERS])
            self.signs=(signs*2-1).to(self.device,torch.bfloat16)
            self.precision=torch.tensor(self.levels,device=self.device,dtype=torch.int32)
            self.error=torch.zeros(1,dtype=torch.int32,device=self.device)
        self.pairs=torch.empty((8192,2),dtype=torch.int64,device=self.device)
        self.host_pairs=[torch.empty((8192,2),dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self.pair_events=[torch.cuda.Event(),torch.cuda.Event()];self.pending=[False,False];self.cursor=0
        with torch.cuda.device(self.device):self.control=LC67Control(control_lib,stream)
        with torch.cuda.stream(stream):self.resident_limits=torch.empty(8192,dtype=torch.int64,device=self.device)
        self.host_limits=[torch.empty(8192,dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self.closed=False;self.failed=False;self.lengths=None
        self.encoder_ready=False;self.stats={'lc67_front_calls':0,'lc1663_encode_calls':0,'lc70_restore_calls':0}

    def bind_layer_restore(self,fuse_qsa):
        symbol='lc67_restore_resident_layers_fused' if fuse_qsa else 'lc67_restore_resident_layers'
        return bind(self.restore_lib,symbol,[P]*8+[I,I,I,P])

    def bind(self,wire):self.wire=wire

    def _encoder(self):
        if self.encoder_ready:return
        with torch.cuda.stream(self.stream):
            self.codes=[torch.empty(12*32*16384,dtype=torch.uint8,device=self.device) for _ in range(2)]
            self.minimum=[torch.empty(12*32*64,dtype=torch.bfloat16,device=self.device) for _ in range(2)]
            self.scale=[torch.empty_like(t) for t in self.minimum]
            self.symbols=torch.empty(32*24*16384,dtype=torch.uint8,device=self.device)
            self.slots=torch.empty_like(self.symbols);self.sizes=torch.empty(32*24,dtype=torch.int16,device=self.device)
            self.used=torch.empty(32,dtype=torch.int32,device=self.device)
            self.rows=torch.empty(32,dtype=torch.int64,device=self.device)
        self.host_rows=torch.empty(32,dtype=torch.int64,pin_memory=True)
        self.side_streams=[torch.cuda.Stream(device=self.device) for _ in range(2)]
        self.encoder_ready=True

    def _launch_encode(self,wire,count):
        padded=(count+3)//4*4;st=self.stream.cuda_stream
        for side,branch in enumerate(self.side_streams):
            branch.wait_stream(self.stream)
            with torch.cuda.stream(branch):
                call(self.pack,self.side_bases[side].data_ptr(),self.rows.data_ptr(),
                     self.signs.data_ptr(),self.precision.data_ptr(),self.fp8_bf16.data_ptr(),
                     self.codes[side].data_ptr(),self.minimum[side].data_ptr(),self.scale[side].data_ptr(),
                     len(LAYERS),padded//4,1-side,side,branch.cuda_stream)
                # No join between a side's quantization and its LC encoder.
                call(self.encode_side,self.codes[side].data_ptr(),self.symbols.data_ptr(),self.slots.data_ptr(),self.sizes.data_ptr(),count,padded,side,branch.cuda_stream)
        for branch in self.side_streams:self.stream.wait_stream(branch)
        call(self.finish_packet,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),self.used.data_ptr(),self.minimum[0].data_ptr(),self.scale[0].data_ptr(),self.minimum[1].data_ptr(),self.scale[1].data_ptr(),self.qsa.data_ptr(),self.rows.data_ptr(),count,padded,st)

    def encode(self,wire,rows):
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        if not 1<=len(rows)<=32 or any(not 0<=r<self.blocks for r in rows):raise ValueError('LC67 rows')
        if wire.data_ptr()!=self.wire.data_ptr():raise ValueError('LC67 graph wire address changed')
        self._encoder();count=len(rows);padded=(count+3)//4*4
        # The preceding native call completed before pinned rows/packet reuse.
        self.lengths=None
        self.host_rows[:padded].copy_(torch.tensor(rows+[rows[-1]]*(padded-count),dtype=torch.int64))
        try:
            with torch.cuda.stream(self.stream):
                self.rows[:padded].copy_(self.host_rows[:padded],non_blocking=True)
                self.control.capture(count,self.used.data_ptr(),lambda:self._launch_encode(wire,count))
                self.lengths=self.control.encode(count)
        except BaseException:
            self.failed=True
            raise
        self.last_count=count;self.calls+=1
        self.stats['lc67_front_calls']+=2;self.stats['lc1663_encode_calls']+=2

    def encoded_lengths(self,count):
        # Already copied by the native launch/wait; no D2H tensor copy or second fence.
        if self.lengths is None or count!=self.last_count:raise ValueError('LC67 lengths unavailable')
        if any(not FRAME_OFFSET+56<=n<=CAPACITY for n in self.lengths):raise ValueError('LC67 encoded length')
        return list(self.lengths)

    def restore(self,wire,pairs):
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        if not pairs:return None
        if len(pairs)>8192 or any(o<0 or o%CAPACITY or o+CAPACITY>wire.numel() or r<0 or r>=self.blocks for o,r in pairs):raise ValueError('LC67 restore range')
        at=self.cursor%2;self.cursor+=1
        if self.pending[at]:self.pair_events[at].synchronize()
        self.host_pairs[at][:len(pairs)].copy_(torch.tensor(pairs,dtype=torch.int64))
        with torch.cuda.stream(self.stream):
            self.pairs[:len(pairs)].copy_(self.host_pairs[at][:len(pairs)],non_blocking=True)
            call(self.restore_fn,wire.data_ptr(),self.pairs.data_ptr(),self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.bf16_fp8.data_ptr(),self.error.data_ptr(),len(pairs),self.stream.cuda_stream)
            # The receive pipeline retains this event until its wire bank can
            # be reused. Never re-record an event already handed to a caller:
            # two pinned pair slots and four receive banks have different
            # lifetimes. Keep a fresh immutable completion for each submission.
            completion=torch.cuda.Event()
            completion.record(self.stream)
            self.pair_events[at]=completion
        self.pending[at]=True;self.decode_calls+=1;self.stats['lc70_restore_calls']+=1
        return completion

    def restore_resident(self,arena,entries):
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        if not entries:return None
        if len(entries)>8192 or any(o<0 or o%4096 or n<FRAME_OFFSET+56 or n>CAPACITY or o+n>arena.numel() or r<0 or r>=self.blocks for o,n,r in entries):raise ValueError('LC67 resident range')
        at=self.cursor%2;self.cursor+=1
        if self.pending[at]:self.pair_events[at].synchronize()
        self.host_pairs[at][:len(entries)].copy_(torch.tensor([(o,r) for o,n,r in entries],dtype=torch.int64))
        self.host_limits[at][:len(entries)].copy_(torch.tensor([n for o,n,r in entries],dtype=torch.int64))
        with torch.cuda.stream(self.stream):
            self.pairs[:len(entries)].copy_(self.host_pairs[at][:len(entries)],non_blocking=True)
            self.resident_limits[:len(entries)].copy_(self.host_limits[at][:len(entries)],non_blocking=True)
            call(self.resident_fn,arena.data_ptr(),self.pairs.data_ptr(),self.resident_limits.data_ptr(),self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.bf16_fp8.data_ptr(),self.error.data_ptr(),len(entries),self.stream.cuda_stream)
            done=torch.cuda.Event();done.record(self.stream);self.pair_events[at]=done
        self.pending[at]=True;self.decode_calls+=1;self.stats['lc70_restore_calls']+=1
        return done

    def prepare_resident_layers(self,arena,entries):
        if self.vector_descriptors and len(entries)>=1024:return self._prepare_resident_vector(arena,entries)
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        if not entries:return None
        if len(entries)>8192 or any(o<0 or o%4096 or n<FRAME_OFFSET+56 or n>CAPACITY or o+n>arena.numel() or r<0 or r>=self.blocks for o,n,r in entries):raise ValueError('LC67 layered resident range')
        if len({r for o,n,r in entries})!=len(entries):raise ValueError('Repeated layered destination')
        for at in (0,1):
            if self.pending[at]:self.pair_events[at].synchronize()
        count=len(entries)
        self.host_pairs[0][:count].copy_(torch.tensor([(o,r) for o,n,r in entries],dtype=torch.int64))
        self.host_limits[0][:count].copy_(torch.tensor([n for o,n,r in entries],dtype=torch.int64))
        with torch.cuda.stream(self.stream):
            self.pairs[:count].copy_(self.host_pairs[0][:count],non_blocking=True)
            self.resident_limits[:count].copy_(self.host_limits[0][:count],non_blocking=True)
            done=torch.cuda.Event();done.record(self.stream);self.pair_events[0]=done
        self.pending[0]=True;self.layer_generation+=1
        # One serial restore worker retains the plan until its stream fence.
        return {'count':count,'generation':self.layer_generation}

    def launch_resident_layers(self,arena,plan,first_layer,layer_count):
        if not plan:return
        if plan['generation']!=self.layer_generation:raise ValueError('Stale resident layer plan')
        if not 0<=first_layer<12 or not 1<=layer_count<=12-first_layer:raise ValueError('Resident layer range')
        chunk=self.layer_entry_chunk or plan['count']
        for first in range(0,plan['count'],chunk):
            count=min(chunk,plan['count']-first)
            call(self.layer_fn,arena.data_ptr(),self.pairs.data_ptr()+first*16,self.resident_limits.data_ptr()+first*8,self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.bf16_fp8.data_ptr(),self.error.data_ptr(),count,first_layer,layer_count,self.stream.cuda_stream)
            self.decode_calls+=1;self.stats['lc70_restore_calls']+=1

    def _prepare_resident_vector(self,arena,entries):
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        if not entries:return None
        count=len(entries)
        if count>8192:raise ValueError('LC67 layered resident range')
        if any(type(v)!=int for triple in entries for v in triple):raise ValueError('Descriptor fields must be integers')
        values=np.asarray(entries,dtype=np.int64)
        if values.shape!=(count,3):raise ValueError('Invalid descriptor shape')
        offsets,lengths,rows=values[:,0],values[:,1],values[:,2]
        if (np.any(offsets<0) or np.any(offsets%4096) or np.any(lengths<FRAME_OFFSET+56)
            or np.any(lengths>CAPACITY) or np.any(offsets>arena.numel()-lengths)
            or np.any(rows<0) or np.any(rows>=self.blocks)):
            raise ValueError('LC67 layered resident range')
        if len(np.unique(rows))!=count:raise ValueError('Repeated layered destination')
        for at in (0,1):
            if self.pending[at]:self.pair_events[at].synchronize()
        target=self.host_pairs[0][:count].numpy()
        np.copyto(target[:,0],offsets);np.copyto(target[:,1],rows)
        np.copyto(self.host_limits[0][:count].numpy(),lengths)
        with torch.cuda.stream(self.stream):
            self.pairs[:count].copy_(self.host_pairs[0][:count],non_blocking=True)
            self.resident_limits[:count].copy_(self.host_limits[0][:count],non_blocking=True)
            done=torch.cuda.Event();done.record(self.stream);self.pair_events[0]=done
        self.pending[0]=True;self.layer_generation+=1
        return {'count':count,'generation':self.layer_generation}

    def check_error(self):
        if self.closed:return
        try:
            with torch.cuda.device(self.device):self.control.restore_complete(self.error.data_ptr())
        except BaseException:
            self.failed=True
            raise

    def decode(self,wire,entries):
        self.restore(wire,[(s*CAPACITY,r) for s,r in entries]);self.check_error()

    def close(self):
        if self.closed:return
        try:
            if not self.failed:self.check_error()
        finally:
            with torch.cuda.device(self.device):self.control.close()
            self.closed=True

