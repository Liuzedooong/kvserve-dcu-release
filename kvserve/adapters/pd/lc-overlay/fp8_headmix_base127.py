"""No-Hadamard FP8 head-wise MixHQ + LC, with grouped QSA INT4.
K uses 256-token channel statistics; V uses per-token D256 statistics.
Native front kernels read FP8 pages directly; restoration writes FP8 directly.
"""
from contextlib import nullcontext
import ctypes as C
import os
from pathlib import Path
import torch
import numpy as np
from lc67_control import LC67Control

CAPACITY=421760
FRAME_OFFSET=15808
LAYERS=list(range(3,48,4))
P=C.c_void_p;I=C.c_int
OPTIONS=set(os.environ.get('CODEC_OPT','rows,vstore,direct,resident,keytile,vtile,mapped,vlc,qsawave,serial,hostfast,lut,descriptors,registers,mailbox,nocodes,layout,restore_async,packetfast').split(','))
_waitlib=C.CDLL(str(Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])/'libcodec-native-wait.so'))
for _name in ('codec_stream_wait','codec_event_wait'):
    _fn=getattr(_waitlib,_name);_fn.argtypes=[P,C.c_uint];_fn.restype=I
class NativeCompletion(torch.cuda.Event):
    def synchronize(self):
        handle=self.cuda_event
        if not handle:return super().synchronize()
        rc=_waitlib.codec_event_wait(handle,20000)
        if rc:raise RuntimeError(('codec_event_wait',rc))

class QuantPart(C.Structure):
    _fields_=[(n,P) for n in ('pointers','precision','codes','minimum','scale')]

_hip=C.CDLL('libamdhip64.so')
_hip.hipHostGetDevicePointer.argtypes=[P,P,I];_hip.hipHostGetDevicePointer.restype=I
def mapped_pointer(tensor):
    address=P()
    rc=_hip.hipHostGetDevicePointer(C.byref(address),tensor.data_ptr(),0)
    if rc:raise RuntimeError(('hipHostGetDevicePointer',rc))
    return address.value

def bind(library,name,args):
    f=getattr(library,name);f.argtypes=args;f.restype=I;return f
def call(f,*args):
    rc=f(*args)
    if rc:raise RuntimeError((f.__name__,rc))


class NativeEventRef:
    def __init__(self,owner):
        self.device=owner.device.index;self.destroy=owner._native_event_destroy;self.handle=P()
        rc=owner._native_event_create(C.byref(self.handle))
        if rc:raise RuntimeError(('create completion event',rc))
    def __del__(self):
        if hasattr(self,'handle') and self.handle.value:self.destroy(self.handle,self.device)

class RestoreTicket:
    """An exclusive event and mailbox lease; external references prevent reuse."""
    def __init__(self,owner,lease):self.owner=owner;self.lease=lease;self.completed=False
    @property
    def cuda_event(self):return self.lease['native_event'].handle.value
    @property
    def device(self):return self.owner.device
    @property
    def event(self):return self
    def wait(self,stream=None):
        stream=stream or torch.cuda.current_stream()
        with torch.cuda.device(stream.device):
            rc=self.owner._native_event_wait(self.cuda_event,stream.cuda_stream)
        if rc:raise RuntimeError(('wait completion event',rc))
    def query(self):
        rc=self.owner._native_event_query(self.cuda_event)
        if rc<0:raise RuntimeError(('query completion event',rc))
        return bool(rc)
    def synchronize(self):
        if self.completed:return
        if self.lease['closed']:
            rc=self.owner._native_event_sync(self.cuda_event)
            if rc:raise RuntimeError(('synchronize completion event',rc))
            self.completed=True;return
        rc=self.owner._async_wait(self.lease['control'].handle,self.owner.stream.cuda_stream,self.lease['error'])
        if rc:raise RuntimeError(('LC67 asynchronous completion',rc))
        if 'waitfused' not in OPTIONS:
            rc=_waitlib.codec_event_wait(self.cuda_event,20000)
            if rc:raise RuntimeError(('Event completion after coherent publication',rc))
        self.completed=True
        if self.lease['error'][0]:raise RuntimeError(('LC67 frame error',self.lease['error'][0]))
    def __del__(self):
        if hasattr(self,'lease') and not self.lease['closed']:self.lease['leased']=False

class LC67Codec:
    wire_rows=32
    payload_bytes=CAPACITY
    raw_bytes=442368
    native=None
    fused=None
    backend='FP8_MixHQ_head4b2b_noHad_LC1663_QSA_INT4_g128_v50_target70_candidate'
    synchronous_encoded_lengths=True
    # A coherent CPU length notification is not the external transport fence.
    # Preserve an explicit producer-stream completion before Mooncake consumes
    # GPU packet pointers, even though the lengths themselves are ready.
    transport_requires_stream_fence=True
    restore_returns_completion=True
    def __init__(self,groups,stream,head_levels=None):
        self.stream=stream;self.device=stream.device;self.calls=0;self.decode_calls=0
        self.tensors=list(groups[0][1]);self.qsa_tensors=list(groups[1][1])
        if len(self.tensors)!=24 or len(self.qsa_tensors)!=12:raise ValueError('Requires 12 FULL and 12 QSA tensors')
        self.blocks=self.tensors[0].shape[0]
        for i,t in enumerate(self.tensors):
            shape=(self.blocks,1,64,256) if i%2==0 else (self.blocks,1,256,64)
            if tuple(t.shape)!=shape or t.dtype not in (torch.uint8,torch.float8_e5m2) or not t.is_contiguous():raise ValueError('Unsupported FULL layout')
        if any(t[0].nbytes!=4096 or not t.is_contiguous() for t in self.qsa_tensors):raise ValueError('Unsupported QSA layout')
        root=Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])
        if 'descriptors' in OPTIONS:
            self._descriptors=C.PyDLL(str(root/'libdescriptor-fast.so'))
            self._fast_rows=self._descriptors.kv_rows;self._fast_rows.argtypes=[C.py_object,P,C.c_int64];self._fast_rows.restype=I
            self._fast_pairs=self._descriptors.kv_pairs;self._fast_pairs.argtypes=[C.py_object,P,C.c_int64,C.c_int64,C.c_int64];self._fast_pairs.restype=I
        self.libs=[C.CDLL(str(root/(f'liblc67-headmix-{part}.so' if part!='control' else 'liblc67-control.so'))) for part in ('key','value','encode','restore','control')]
        if 'mailbox' in OPTIONS:
            self.libs[4]=C.CDLL(str(root/(('libpage-control-poll-'+os.environ.get('POLL_US','1000')+'.so') if 'poll' in OPTIONS else ('libpage-control-batch-'+os.environ.get('PUBLISH_MODE','1')+'.so'))))
        self._async_controls=[]
        if 'restore_async' in OPTIONS:
            self._async_lib=C.CDLL(str(root/('libpage-control-complete43.so' if 'waitfused' in OPTIONS else 'libpage-control-eventnode.so')))
            self._async_launch=bind(self._async_lib,'lc67_async_launch',[P,P,I])
            self._async_wait=bind(self._async_lib,'lc67_async_wait',[P,P,P])
            self._async_ready=bind(self._async_lib,'lc67_async_ready',[P])
            self._native_event_create=bind(self._async_lib,'lc67_event_create',[P])
            self._native_event_attach=bind(self._async_lib,'lc67_event_attach',[P,P])
            self._native_event_destroy=bind(self._async_lib,'lc67_event_destroy',[P,I])
            self._native_event_wait=bind(self._async_lib,'lc67_event_wait',[P,P])
            self._native_event_sync=bind(self._async_lib,'lc67_event_sync',[P])
            self._native_event_query=bind(self._async_lib,'lc67_event_query',[P])
        self.key=bind(self.libs[0],'qwen_key_packed',[QuantPart,P,P,I,I,P])
        self.value=bind(self.libs[1],'qwen_value_wide',[QuantPart,P,P,I,I,P])
        if 'keytile' in OPTIONS or 'vtile' in OPTIONS:
            self._tiles=C.CDLL(str(root/os.environ.get('KEY_PORT_LIB','libfp8-front-tiles.so')))
            if 'keytile' in OPTIONS:self.key=bind(self._tiles,'headmix_key_tile',[QuantPart,P,P,I,I,P])
            if 'vtile' in OPTIONS:self.value=bind(self._tiles,'headmix_value_tile',[QuantPart,P,P,I,I,P])
        if 'vlc' in OPTIONS:
            self._vlc=C.CDLL(str(root/('libfp8-value-lc-tuned.so' if 'lctune' in OPTIONS else ('libfp8-value-lc-extrema-'+os.environ['VALUE_EXTREMA']+'.so' if os.environ.get('VALUE_EXTREMA','0')!='0' else 'libfp8-value-lc-optional.so') if 'nocodes' in OPTIONS else 'libfp8-value-lc-fused.so')))
            self.value_lc=bind(self._vlc,('headmix_value_lc_'+os.environ.get('LC_TUNE','1663') if 'lctune' in OPTIONS else 'headmix_value_lc'),[QuantPart,P,I,P,P,P])
        if 'vcodec' in OPTIONS:
            self._vcodec=C.CDLL(str(root/'libfp8-value-codec-tune.so'))
            self.value_lc=bind(self._vcodec,'headmix_value_codec_'+os.environ.get('VALUE_CODEC','1663_2'),[QuantPart,P,I,P,P,P])
        if 'kvencode' in OPTIONS:
            self._mixed=C.CDLL(str(root/os.environ.get('MIXED_PORT_LIB','libfp8-mixed-encode.so')))
            self.mixed_encode=bind(self._mixed,'headmix_mixed_'+os.environ.get('KV_ENCODE','0_2'),[P,QuantPart,P,I,I,P,P,P])
        if 'metafront' in OPTIONS or 'metamixed' in OPTIONS:
            self._km=C.CDLL(str(root/'libfp8-key-metadata.so'));self._vm=C.CDLL(str(root/'libfp8-value-metadata.so'));self._pm=C.CDLL(str(root/'libfp8-packet-metadata.so'))
            self.key_meta=bind(self._km,'headmix_key_meta',[QuantPart,P,P,I,I,P])
            self.value_meta=bind(self._vm,'headmix_value_meta',[QuantPart,P,I,P,P,P,I,P])
            self.finish_metadata=bind(self._pm,'headmix_finish_metadata',[P]*10+[I,I,P])
        if 'metamixed' in OPTIONS:
            self._mixedmeta=C.CDLL(str(root/'libfp8-mixed-metadata.so'))
            self.mixed_meta=bind(self._mixedmeta,'headmix_mixed_meta_'+os.environ.get('KV_ENCODE','0_2'),[P,QuantPart,P,I,I,P,P,P,P])
        if 'klc' in OPTIONS:
            self._klc=C.CDLL(str(root/('libfp8-key-lc-shared.so' if 'kshared' in OPTIONS else 'libfp8-key-lc-tuned.so' if 'lctune' in OPTIONS else 'libfp8-key-lc-fused.so')))
            self.key=bind(self._klc,'headmix_key_stats',[QuantPart,P,P,I,I,P])
            self.key_lc=bind(self._klc,('headmix_key_lc_'+os.environ.get('LC_TUNE','1663') if 'lctune' in OPTIONS and 'kshared' not in OPTIONS else 'headmix_key_lc'),[QuantPart,P,I,P,P,P])
        self.gather_value=bind(self.libs[2],'lc67_gather_value',[P,P,P,I,P])
        self.encode_side=bind(self.libs[2],'lc67_encode_side',[P]*4+[I,I,I,P])
        self.finish_packet=bind(self.libs[2],'lc67_finish_packet',[P]*10+[I,I,P])
        if 'qsawave' in OPTIONS:
            self._qsa_fast=C.CDLL(str(root/'libfp8-qsa-wave.so'))
            self.finish_packet=bind(self._qsa_fast,'headmix_finish_fast',[P]*10+[I,I,P])
        if 'packetfast' in OPTIONS:
            self._packetfast=C.CDLL(str(root/'libfp8-packet-1.so'))
            self.finish_packet=bind(self._packetfast,'headmix_finish_packetfast',[P]*10+[I,I,P])
        if 'direct' in OPTIONS:
            self._encode_opt=C.CDLL(str(root/'liblc67-headmix-encode-direct.so'))
            self.encode_side=bind(self._encode_opt,'lc67_encode_side',[P]*4+[I,I,I,P])
        if 'kcodec' in OPTIONS:
            self._kcodec=C.CDLL(str(root/'libfp8-key-codec-tune.so'))
            self.encode_side=bind(self._kcodec,'headmix_key_codec_'+os.environ.get('KEY_CODEC','1663_2'),[P]*4+[I,I,I,P])
        if 'fused' in OPTIONS or 'half' in OPTIONS or 'vstore' in OPTIONS:
            self._restore_opt=C.CDLL(str(root/(('libfp8-restore-split-'+os.environ.get('SPLIT_ORDER','1')+'.so') if 'splitrestore' in OPTIONS else (('libfp8-restore-value-precision-' if os.environ.get('RESTORE_VARIANT')=='value' else 'libfp8-restore-precision-')+os.environ.get('RESTORE_OCC','2')+'.so' if os.environ.get('RESTORE_VARIANT','base')!='base' else 'libfp8-restore-layout-11.so') if 'layout' in OPTIONS else ('libfp8-restore-registers-'+os.environ.get('RESTORE_REGISTERS','v')+'.so') if 'registers' in OPTIONS else ('libfp8-restore-lut-'+os.environ.get('RESTORE_LUT','kv')+'.so') if 'lut' in OPTIONS else 'liblc67-headmix-restore-vstore.so' if 'vstore' in OPTIONS else 'liblc67-headmix-restore-half.so' if 'half' in OPTIONS else 'liblc67-headmix-restore-fused.so')))
            self.restore_fn=bind(self._restore_opt,'lc67_restore_fused',[P]*6+[I,P])
        else:self.restore_fn=bind(self.libs[3],'lc67_restore',[P]*6+[I,P])
        if 'restoreport' in OPTIONS:
            self._restore_opt=C.CDLL(str(root/os.environ.get('RESTORE_PORT_LIB','libfp8-restore-port40-'+os.environ.get('RESTORE_PORT','scan')+'.so')))
            self.restore_fn=bind(self._restore_opt,'lc67_restore_fused',[P]*6+[I,P])
        if 'packetjoin' in OPTIONS:
            self._packetjoin=C.CDLL(str(root/('libfp8-packet-join46-'+os.environ.get('PACKET_JOIN','2')+'.so')))
            self.finish_packet=bind(self._packetjoin,'headmix_finish_joined',[P]*10+[I,I,P])
        if 'jointquant' in OPTIONS:
            self._jointquant=C.CDLL(str(root/('libfp8-joint-quant48-'+os.environ.get('JOINT_OCC','2')+'.so')))
            self.key=bind(self._jointquant,'headmix_joint_stats',[QuantPart,P,P,I,I,P])
            self.joint_quant_lc=bind(self._jointquant,'headmix_joint_quant_lc',[QuantPart,QuantPart,P,I,I,P,P,P])
        if 'packetvector' in OPTIONS:
            self._packetvector=C.CDLL(str(root/'libfp8-packet-vector50.so'))
            self.finish_packet=bind(self._packetvector,'headmix_finish_vector_meta',[P]*10+[I,I,P])
        self._restore_graphs={}

        resident_lib=self._restore_opt if 'resident' in OPTIONS else self.libs[3]
        if 'resident' in OPTIONS:self.libs[3]=resident_lib # Native L3 runtime binds this exported library directly.
        self.resident_fn=bind(resident_lib,'lc67_restore_resident',[P]*7+[I,P])
        self.fuse_qsa='resident' in OPTIONS or os.environ.get('KVSERVE_LC_FUSE_QSA','0')=='1'
        self.layer_fn=bind(resident_lib,'lc67_restore_resident_layers_fused' if self.fuse_qsa else 'lc67_restore_resident_layers',[P]*7+[I,I,I,P])
        self.layer_generation=0
        self.layer_entry_chunk=int(os.environ.get('KVSERVE_LC_ENTRY_CHUNK','0'))
        if self.layer_entry_chunk not in (0,32,64,128,256,512,1024):raise ValueError('Unsupported LC restore entry chunk')
        self.vector_descriptors=os.environ.get('KVSERVE_LC_VECTOR_DESCRIPTORS','0')=='1'
        with torch.cuda.stream(stream):
            self.bases=torch.tensor([t.data_ptr() for t in self.tensors],dtype=torch.int64,device=self.device)
            self.side_bases=[torch.tensor([t.data_ptr() for t in self.tensors[side::2]],dtype=torch.int64,device=self.device) for side in (0,1)]
            self.qsa=torch.tensor([t.data_ptr() for t in self.qsa_tensors],dtype=torch.int64,device=self.device)
            if head_levels is None:
                from headmix_config import rank_levels
                head_levels,self.mask_sha256,self.unique_head=rank_levels(torch.distributed.get_rank(),torch.distributed.get_world_size())
            else:self.mask_sha256='UNIT_TEST_ONLY';self.unique_head=None
            assert len(head_levels)==12 and all(x in (2,3) for x in head_levels)
            self.head_levels=list(head_levels)
            self.signs=torch.tensor(head_levels,device=self.device,dtype=torch.int16) # LUT precision counts, not Hadamard signs.
            self.precision=[torch.tensor(head_levels,device=self.device,dtype=torch.int32) for _ in (0,1)]
            self.error=torch.zeros(1,dtype=torch.int32,device=self.device)
        self.pairs=torch.empty((8192,2),dtype=torch.int64,device=self.device)
        self.host_pairs=[torch.empty((8192,2),dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self.pair_events=[torch.cuda.Event(),torch.cuda.Event()];self.pending=[False,False];self.cursor=0
        self._pair_values=[(C.c_int64*(8192*2)).from_address(t.data_ptr()) for t in self.host_pairs]
        with torch.cuda.device(self.device):self.control=LC67Control(self.libs[4],stream)
        with torch.cuda.stream(stream):self.resident_limits=torch.empty(8192,dtype=torch.int64,device=self.device)
        self.host_limits=[torch.empty(8192,dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self._limit_values=[(C.c_int64*8192).from_address(t.data_ptr()) for t in self.host_limits]
        self.pair_addresses=[mapped_pointer(t) for t in self.host_pairs] if "mapped" in OPTIONS else [self.pairs.data_ptr()]*2
        self.limit_addresses=[mapped_pointer(t) for t in self.host_limits] if "mapped" in OPTIONS else [self.resident_limits.data_ptr()]*2
        self.closed=False;self.failed=False;self.lengths=None
        self.encoder_ready=False;self.stats={'lc67_front_calls':0,'lc1663_encode_calls':0,'lc70_restore_calls':0}

    def bind(self,wire):self.wire=wire

    def _encoder(self):
        if self.encoder_ready:return
        with torch.cuda.stream(self.stream):
            self.codes=[torch.empty(0 if "nocodes" in OPTIONS and (side==1 or "klc" in OPTIONS or "jointquant" in OPTIONS) else 12*32*16384,dtype=torch.uint8,device=self.device) for side in range(2)]
            self.minimum=[torch.empty(12*32*64,dtype=torch.bfloat16,device=self.device) for _ in range(2)]
            self.scale=[torch.empty_like(t) for t in self.minimum]
            self.symbols=torch.empty(0 if "direct" in OPTIONS else 32*24*16384,dtype=torch.uint8,device=self.device)
            self.slots=torch.empty(32*24*16384,dtype=torch.uint8,device=self.device);self.sizes=torch.empty(32*24,dtype=torch.int16,device=self.device)
            self.used=torch.empty(32,dtype=torch.int32,device=self.device)
            self.rows=torch.empty(32,dtype=torch.int64,device=self.device)
        self.host_rows=torch.empty(32,dtype=torch.int64,pin_memory=True)
        self._row_values=(C.c_int64*32).from_address(self.host_rows.data_ptr())
        self.row_address=mapped_pointer(self.host_rows) if "mapped" in OPTIONS else self.rows.data_ptr()
        self.side_streams=[torch.cuda.Stream(device=self.device) for _ in range(2)]
        self.encoder_ready=True

    def _launch_encode(self,wire,count):
        padded=(count+3)//4*4;st=self.stream.cuda_stream
        parts=[QuantPart(self.side_bases[side].data_ptr(),self.precision[side].data_ptr(),self.codes[side].data_ptr(),self.minimum[side].data_ptr(),self.scale[side].data_ptr()) for side in (0,1)]
        if 'jointquant' in OPTIONS:
            call(self.key,parts[0],self.row_address,self.signs.data_ptr(),padded//4,64,st)
            call(self.joint_quant_lc,parts[0],parts[1],self.row_address,padded//4,count,self.slots.data_ptr(),self.sizes.data_ptr(),st)
            call(self.finish_packet,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),self.used.data_ptr(),self.minimum[0].data_ptr(),self.scale[0].data_ptr(),self.minimum[1].data_ptr(),self.scale[1].data_ptr(),self.qsa.data_ptr(),self.row_address,count,padded,st)
            return
        if 'metamixed' in OPTIONS:
            call(self.key_meta,parts[0],self.row_address,wire.data_ptr(),count,64,st)
            call(self.mixed_meta,self.codes[0].data_ptr(),parts[1],self.row_address,padded//4,count,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),st)
            call(self.finish_metadata,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),self.used.data_ptr(),self.minimum[0].data_ptr(),self.scale[0].data_ptr(),self.minimum[1].data_ptr(),self.scale[1].data_ptr(),self.qsa.data_ptr(),self.row_address,count,padded,st)
            return
        if 'metafront' in OPTIONS:
            call(self.key_meta,parts[0],self.row_address,wire.data_ptr(),count,64,st)
            call(self.encode_side,self.codes[0].data_ptr(),self.symbols.data_ptr(),self.slots.data_ptr(),self.sizes.data_ptr(),count,padded,0,st)
            call(self.value_meta,parts[1],self.row_address,padded//4,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),count,st)
            call(self.finish_metadata,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),self.used.data_ptr(),self.minimum[0].data_ptr(),self.scale[0].data_ptr(),self.minimum[1].data_ptr(),self.scale[1].data_ptr(),self.qsa.data_ptr(),self.row_address,count,padded,st)
            return
        if 'kvencode' in OPTIONS:
            call(self.key,parts[0],self.row_address,self.signs.data_ptr(),padded//4,int(os.environ.get('KEY_COLUMNS','64')),st)
            call(self.mixed_encode,self.codes[0].data_ptr(),parts[1],self.row_address,padded//4,count,self.slots.data_ptr(),self.sizes.data_ptr(),st)
            call(self.finish_packet,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),self.used.data_ptr(),self.minimum[0].data_ptr(),self.scale[0].data_ptr(),self.minimum[1].data_ptr(),self.scale[1].data_ptr(),self.qsa.data_ptr(),self.row_address,count,padded,st)
            return
        for side,(entry,threads) in enumerate(((self.key,int(os.environ.get("KEY_COLUMNS","64")) if "keytile" in OPTIONS else 1024),(self.value,512))):
            branch=self.stream if "serial" in OPTIONS else self.side_streams[side]
            if branch!=self.stream:branch.wait_stream(self.stream)
            with torch.cuda.stream(branch):
                # Native kernels fuse paged FP8 reads, layout addressing, reduction and quantization.
                pages=self.rows
                if side==0 and 'klc' in OPTIONS:
                    call(self.key,parts[0],self.row_address,self.signs.data_ptr(),padded//4,threads,branch.cuda_stream)
                    call(self.key_lc,parts[0],self.row_address,padded//4,self.slots.data_ptr(),self.sizes.data_ptr(),branch.cuda_stream)
                elif side==1 and 'vlc' in OPTIONS:
                    call(self.value_lc,parts[side],self.row_address,padded//4,self.slots.data_ptr(),self.sizes.data_ptr(),branch.cuda_stream)
                else:
                    call(entry,parts[side],self.row_address,self.signs.data_ptr(),padded//4,threads,branch.cuda_stream)
                    # No join between a side's quantization and its LC encoder.
                    call(self.encode_side,self.codes[side].data_ptr(),self.symbols.data_ptr(),self.slots.data_ptr(),self.sizes.data_ptr(),count,padded,side,branch.cuda_stream)
        if "serial" not in OPTIONS:
            for branch in self.side_streams:self.stream.wait_stream(branch)
        call(self.finish_packet,self.slots.data_ptr(),self.sizes.data_ptr(),wire.data_ptr(),self.used.data_ptr(),self.minimum[0].data_ptr(),self.scale[0].data_ptr(),self.minimum[1].data_ptr(),self.scale[1].data_ptr(),self.qsa.data_ptr(),self.row_address,count,padded,st)

    def encode(self,wire,rows):
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        if not 1<=len(rows)<=32 or ("descriptors" not in OPTIONS and any(not 0<=r<self.blocks for r in rows)):raise ValueError('LC67 rows')
        if wire.data_ptr()!=self.wire.data_ptr():raise ValueError('LC67 graph wire address changed')
        self._encoder();count=len(rows);padded=(count+3)//4*4
        # The preceding native call completed before pinned rows/packet reuse.
        self.lengths=None
        if 'descriptors' in OPTIONS:
            if self._fast_rows(rows,self.host_rows.data_ptr(),self.blocks)!=count:raise RuntimeError("Native row count mismatch")
        elif 'rows' in OPTIONS:
            for i in range(padded):self._row_values[i]=rows[i] if i<count else rows[-1]
        else:self.host_rows[:padded].copy_(torch.tensor(rows+[rows[-1]]*(padded-count),dtype=torch.int64))
        try:
            with (nullcontext() if "hostfast" in OPTIONS and "mapped" in OPTIONS and count in self.control.counts and torch.cuda.current_device()==self.device.index else torch.cuda.stream(self.stream)):
                if "mapped" not in OPTIONS:self.rows[:padded].copy_(self.host_rows[:padded],non_blocking=True)
                self.control.capture(count,self.used.data_ptr(),lambda:self._launch_encode(wire,count))
                self.lengths=self.control.encode(count)
                if 'spin' in OPTIONS:
                    call(_waitlib.codec_stream_wait,self.stream.cuda_stream,20000)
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
        wire_bytes=wire.numel()
        if len(pairs)>8192 or ("descriptors" not in OPTIONS and any(o<0 or o%CAPACITY or o+CAPACITY>wire_bytes or r<0 or r>=self.blocks for o,r in pairs)):raise ValueError('LC67 restore range')
        at=self.cursor%2;self.cursor+=1
        if self.pending[at]:self.pair_events[at].synchronize()
        if 'descriptors' in OPTIONS:
            if self._fast_pairs(pairs,self.host_pairs[at].data_ptr(),wire_bytes,self.blocks,CAPACITY)!=len(pairs):raise RuntimeError("Native pair count mismatch")
        elif 'rows' in OPTIONS:
            for i,(offset,target) in enumerate(pairs):
                self._pair_values[at][2*i]=offset;self._pair_values[at][2*i+1]=target
        else:self.host_pairs[at][:len(pairs)].copy_(torch.tensor(pairs,dtype=torch.int64))
        with (nullcontext() if "hostfast" in OPTIONS and "mapped" in OPTIONS and "graph" not in OPTIONS and torch.cuda.current_device()==self.device.index else torch.cuda.stream(self.stream)):
            if "mapped" not in OPTIONS:self.pairs[:len(pairs)].copy_(self.host_pairs[at][:len(pairs)],non_blocking=True)
            if 'restore_async' in OPTIONS and 'mapped' in OPTIONS and len(pairs)<=8192:
                completion=self._submit_restore_async(wire,at,len(pairs))
                self.pair_events[at]=completion;self.pending[at]=True
                self.decode_calls+=1;self.stats['lc70_restore_calls']+=1
                return completion
            def launch():
                call(self.restore_fn,wire.data_ptr(),self.pair_addresses[at],self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.error.data_ptr(),len(pairs),self.stream.cuda_stream)
            if 'graph' in OPTIONS and len(pairs)<=32 and wire.data_ptr()==self.wire.data_ptr():
                key=(len(pairs),at) if "mapped" in OPTIONS else len(pairs)
                if key not in self._restore_graphs:
                    self.stream.synchronize()
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=self.stream):launch()
                    self._restore_graphs[key]=graph
                self._restore_graphs[key].replay()
            else:launch()
            # The receive pipeline retains this event until its wire bank can
            # be reused. Never re-record an event already handed to a caller:
            # two pinned pair slots and four receive banks have different
            # lifetimes. Keep a fresh immutable completion for each submission.
            completion=NativeCompletion() if 'spin' in OPTIONS else torch.cuda.Event()
            completion.record(self.stream)
            self.pair_events[at]=completion
        self.pending[at]=True;self.decode_calls+=1;self.stats['lc70_restore_calls']+=1
        return completion

    def _submit_restore_async(self,wire,at,count):
        key=(wire.data_ptr(),at,count)
        lease=next((x for x in self._async_controls if x['key']==key and not x['leased'] and not x['closed'] and self._async_ready(x['control'].handle)==1),None)
        if lease is None:
            lease=dict(key=key,leased=True,closed=False,control=LC67Control(self._async_lib,self.stream),error=(I*1)(),wire=wire)
            lease['native_event']=NativeEventRef(self)
            rc=self._native_event_attach(lease['control'].handle,lease['native_event'].handle)
            if rc:raise RuntimeError(('attach completion event',rc))
            self._async_controls.append(lease)
        lease['leased']=True
        control=lease['control']
        try:
            control.capture(1,self.error.data_ptr(),lambda:call(self.restore_fn,wire.data_ptr(),self.pair_addresses[at],self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.error.data_ptr(),count,self.stream.cuda_stream))
            # Native controller's length slot carries the device error word.
            # Graph key includes count; publication always reads one error word.
            rc=self._async_launch(control.handle,self.stream.cuda_stream,1)
            if rc:raise RuntimeError(('restore async launch',rc))
            return RestoreTicket(self,lease)
        except BaseException:
            self.failed=True
            raise

    def restore_resident(self,arena,entries):
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        if not entries:return None
        if len(entries)>8192 or any(o<0 or o%4096 or n<FRAME_OFFSET+56 or n>CAPACITY or o+n>arena.numel() or r<0 or r>=self.blocks for o,n,r in entries):raise ValueError('LC67 resident range')
        at=self.cursor%2;self.cursor+=1
        if self.pending[at]:self.pair_events[at].synchronize()
        if 'resident' in OPTIONS:
            for i,(offset,length,row) in enumerate(entries):
                self._pair_values[at][2*i]=offset;self._pair_values[at][2*i+1]=row;self._limit_values[at][i]=length
        else:
            self.host_pairs[at][:len(entries)].copy_(torch.tensor([(o,r) for o,n,r in entries],dtype=torch.int64))
            self.host_limits[at][:len(entries)].copy_(torch.tensor([n for o,n,r in entries],dtype=torch.int64))
        with torch.cuda.stream(self.stream):
            self.pairs[:len(entries)].copy_(self.host_pairs[at][:len(entries)],non_blocking=True)
            self.resident_limits[:len(entries)].copy_(self.host_limits[at][:len(entries)],non_blocking=True)
            if 'resident' in OPTIONS:
                call(self.layer_fn,arena.data_ptr(),self.pairs.data_ptr(),self.resident_limits.data_ptr(),self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.error.data_ptr(),len(entries),0,12,self.stream.cuda_stream)
            else:
                call(self.resident_fn,arena.data_ptr(),self.pairs.data_ptr(),self.resident_limits.data_ptr(),self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.error.data_ptr(),len(entries),self.stream.cuda_stream)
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
        if 'resident' in OPTIONS:
            for i,(offset,length,row) in enumerate(entries):
                self._pair_values[0][2*i]=offset;self._pair_values[0][2*i+1]=row;self._limit_values[0][i]=length
        else:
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
            call(self.layer_fn,arena.data_ptr(),self.pairs.data_ptr()+first*16,self.resident_limits.data_ptr()+first*8,self.bases.data_ptr(),self.qsa.data_ptr(),self.signs.data_ptr(),self.error.data_ptr(),count,first_layer,layer_count,self.stream.cuda_stream)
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
            with torch.cuda.device(self.device):
                for lease in self._async_controls:
                    if not lease['closed']:
                        lease['control'].close();lease['closed']=True
                self.control.close()
            self.closed=True

