"""Startup-fixed, I/O-independent Qwen3.8 component profiles and versioned formats."""
from dataclasses import asdict,dataclass
import torch
import os
from codec import ObjectCodec
from native_codec import HybridCodec
from composed_codec import ComposedKVCodec
from source_profiles import resolve_profile
from qwen_mixhq_profile import MIXHQ_PROFILE, kv_head_for_rank

NAMES={'int4':'int4-g128','int8':'int8-g128','mixhq':'mixhq4-bitpack4',
       'composed':'hadamard-mixhq4-bitpack4'}

@dataclass(frozen=True)
class QwenProfile:
    arm:str
    source_name:str
    wire_format:str
    full_group_size:int
    state_policy:str
    qsa_policy:str='raw-bf16'

@dataclass(frozen=True)
class EncodedObject:
    event:object
    address:int
    stride:int
    payload_bytes:int
    format:str

class EventCodec:
    def __init__(self,inner,stream,wire_format,row_count,batch_limit):
        self.inner=inner;self.stream=stream;self.format=wire_format;self.wire=None
        self.row_count=row_count;self.batch_limit=batch_limit
        self.wire_rows=getattr(inner,'wire_rows',batch_limit)
    def __getattr__(self,name):return getattr(self.inner,name)
    def bind(self,wire):
        if (wire.dtype!=torch.uint8 or not wire.is_cuda or wire.device!=self.stream.device
                or wire.ndim!=2 or not wire.is_contiguous() or wire.shape[1]!=self.payload_bytes
                or wire.shape[0]<self.batch_limit):
            raise ValueError('Wire allocation is incompatible with the fixed profile')
        if self.wire is not None and self.wire.data_ptr()!=wire.data_ptr():
            raise ValueError('Immutable runtime cannot rebind a different wire allocation')
        self.wire=wire
        if hasattr(self.inner,'bind'):self.inner.bind(wire)
    def enqueue_encode(self,wire,rows):
        if self.wire is None or wire.data_ptr()!=self.wire.data_ptr():raise ValueError('Unregistered wire')
        if not 1<=len(rows)<=self.batch_limit or any(type(r)!=int or not 0<=r<self.row_count for r in rows):
            raise ValueError('Invalid registered source row/batch')
        self.inner.encode(wire,rows)
    def encode(self,wire,rows):
        self.enqueue_encode(wire,rows)
        event=torch.cuda.Event();event.record(self.stream)
        return EncodedObject(event,wire.data_ptr(),wire.stride(0),self.payload_bytes,self.format)
    def _checked_entries(self,wire,entries):
        if self.wire is None or wire.data_ptr()!=self.wire.data_ptr():raise ValueError('Unregistered wire')
        unique={}
        for slot,row in entries:
            if type(slot)!=int or type(row)!=int or not 0<=slot<self.batch_limit or not 0<=row<self.row_count:
                raise ValueError('Invalid registered restore row/batch')
            if row in unique and unique[row]!=slot:raise ValueError('Conflicting restore destinations')
            unique[row]=slot
        entries=[(slot,row) for row,slot in unique.items()]
        return entries
    def decode(self,wire,entries):
        entries=self._checked_entries(wire,entries)
        self.inner.decode(wire,entries)
        event=torch.cuda.Event();event.record(self.stream)
        return event
    def decode_host(self,wire,host,entries,copy_stream):
        """Own validation + H2D + decode together; a caller cannot supply a forged proof."""
        entries=self._checked_entries(wire,entries)
        if not hasattr(self.inner,'validate_host'):raise TypeError('Profile has no host validation fast path')
        if (host.is_cuda or host.dtype!=torch.uint8 or host.ndim!=2 or host.shape[1]!=self.payload_bytes
                or not host.is_pinned() or any(slot>=host.shape[0] for slot,_ in entries)):
            raise ValueError('Invalid pinned packet source')
        self.inner.validate_host(host,entries)
        copy_stream.wait_stream(self.stream)
        with torch.cuda.stream(copy_stream):
            wire[:host.shape[0]].copy_(host,non_blocking=True)
            copied=torch.cuda.Event();copied.record(copy_stream)
        self.stream.wait_event(copied)
        self.inner._decode_host_checked(wire,entries)
        done=torch.cuda.Event();done.record(self.stream)
        return copied,done
    def close(self):
        if hasattr(self.inner,'close'):self.inner.close()
        else:self.stream.synchronize()

def select_profile(config):
    if isinstance(config,dict):
        if set(config)-{'name','pipeline','transformer','quantizer','codec','group_size','quantizer_config'}:
            raise ValueError('Unknown Qwen profile options')
        name=config.get('name')
        arm=next((a for a,n in NAMES.items() if n==name),name)
        if arm not in NAMES:raise ValueError('Unknown fixed Qwen profile')
        original=resolve_profile(NAMES[arm])
        expected={'pipeline':['transformer','quantizer','codec'],'transformer':original.transformer,
                  'quantizer':original.quantizer,'codec':original.codec,
                  'group_size':256 if arm in ('mixhq','composed') else 128}
        for k,v in expected.items():
            if k in config and config[k]!=v:raise ValueError(f'Unsupported Qwen {k}: {config[k]}')
        if config.get('quantizer_config',{}) not in ({},{'axis':'token','num_levels':15}):
            raise ValueError('Unsupported quantizer configuration')
        if config.get('quantizer_config') and arm not in ('mixhq','composed'):
            raise ValueError('MixHQ options are not valid for integer symmetric quantization')
    elif isinstance(config,str):
        arm=next((a for a,n in NAMES.items() if n==config),config)
    else:raise TypeError('Fixed profile name or mapping required')
    if arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
        return QwenProfile('composed','selected153-noHad-MixHQ-levels23-LC', 'qwen38-selected153-group4-v1',256,'gdn130-int4-g128','qsa-int4-g128')
    if arm=='raw':return QwenProfile('raw','raw','qwen38-hybrid-raw-v3',0,'raw-fp32-and-bf16')
    if arm not in NAMES:raise ValueError(f'Unknown Qwen profile: {arm}')
    resolve_profile(NAMES[arm])
    group=256 if arm in ('mixhq','composed') else 128
    return QwenProfile(arm,NAMES[arm],f'qwen38-hybrid-{arm}-g{group}-v3',group,
                       'gdn-fp32-generic-int4-g128+conv-bf16-native-int4-g128')


class Int8FullCodec:
    """The source INT8 GPU reference algorithm, adapted to physical FULL+QSA rows."""
    wire_rows=8
    native=None
    backend='portable_PyTorch_HIP_symmetric_int8_g128'
    def __init__(self,groups,stream):
        self.stream=stream;self.parts=[];off=0
        self.raw_bytes=sum(t[0].nbytes for _,ts,_ in groups for t in ts)
        for _,ts,quant in groups:
            for t in ts:
                if t.dtype!=torch.bfloat16 or not t.is_contiguous():raise ValueError('INT8 FULL requires BF16 dense rows')
                n=t[0].numel()
                if n%128:raise ValueError('INT8 group alignment')
                size=n+n//128*4 if quant else t[0].nbytes
                self.parts.append((t,quant,off,size));off+=size
        self.payload_bytes=off;self.calls=0
    def bind(self,wire):self.wire=wire
    def encode(self,wire,rows):
        if not 1<=len(rows)<=8:raise ValueError('Invalid INT8 batch')
        with torch.cuda.stream(self.stream):
            for slot,row in enumerate(rows):
                for t,quant,off,size in self.parts:
                    target=wire[slot,off:off+size]
                    if quant:
                        x=t[row].reshape(-1,128).float()
                        peak=x.abs().amax(-1)
                        scale=torch.where(peak>0,peak/127.,torch.ones_like(peak))
                        q=torch.round(x/scale[:,None]).clamp(-127,127).to(torch.int8)
                        target[:q.numel()].copy_(q.flatten().view(torch.uint8))
                        target[q.numel():].copy_(scale.contiguous().view(torch.uint8))
                    else:target.copy_(t[row].flatten().view(torch.uint8))
        self.calls+=1
    def decode(self,wire,entries):
        with torch.cuda.stream(self.stream):
            for slot,row in entries:
                for t,quant,off,size in self.parts:
                    source=wire[slot,off:off+size]
                    if quant:
                        n=t[row].numel()
                        q=source[:n].view(torch.int8).reshape(-1,128).float()
                        scale=source[n:].view(torch.float32)
                        t[row].copy_((q*scale[:,None]).reshape(t[row].shape).to(t.dtype))
                    else:t[row].flatten().view(torch.uint8).copy_(source)
    def close(self):self.stream.synchronize()


def create_codecs(groups,stream,config,*,rank,tp_size):
    spec=select_profile(config)
    if spec.arm=='raw':
        codecs={k:ObjectCodec([(dt,ts,False) for dt,ts,_ in g],stream) for k,g in groups.items()}
    else:
        full=groups['kv']
        if spec.arm=='int4':kv=HybridCodec(full,stream,'kv')
        elif spec.arm=='int8':kv=Int8FullCodec(full,stream)
        elif spec.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
            from storage_selected153 import create_main
            kv=create_main(full,stream,rank,tp_size)
        else:kv=ComposedKVCodec(full,stream,spec.arm=='composed')
        from storage_gdn130 import StorageGDN
        codecs={'kv':kv,'state':StorageGDN(groups['state'],stream,'state')}
    for name,c in codecs.items():
        if not hasattr(c,'backend'):
            c.backend=('native_C_HIP_BF16_INT4+generic_FP32_INT4' if spec.arm!='raw' else 'raw_copy')
    return spec,{name:EventCodec(c,stream,spec.wire_format+'-'+name,
        min(t.shape[0] for _,ts,_ in groups[name] for t in ts),getattr(c,'wire_rows',8) if name=='kv' else (1 if spec.arm=='raw' else 4))
        for name,c in codecs.items()}


def backend_stats(codecs):
    return {name:dict(backend=c.backend,encode_calls=getattr(getattr(c,'native',None),'calls',getattr(c,'calls',0)),
                      native_C_calls=getattr(getattr(c,'native',None),'calls',0),
                      operators=dict(getattr(c,'stats',{}))) for name,c in codecs.items()}
