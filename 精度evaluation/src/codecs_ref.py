"""Portable CPU reference for Qwen3.8 snapshots and KVS1 artifacts.

Hadamard uses deterministic Rademacher signs and normalized FWHT chunks.
MixHQ-style affine entries use local ranges and optional component calibration.
"""
from dataclasses import replace
import io
import sys
sys.path.insert(0,'/work/vendor')
import math
import re
import torch

from codec_profiles import METHODS, Profile, resolve


def fwht(x):
    pieces=[];start=0;remaining=x.shape[-1]
    while remaining:
        n=1<<(remaining.bit_length()-1)
        y=x[...,start:start+n].clone()
        h=1
        while h<n:
            shape=y.shape
            view=y.reshape(*shape[:-1],-1,h*2)
            a=view[...,:h].clone();b=view[...,h:].clone()
            view[...,:h]=a+b;view[...,h:]=a-b
            h*=2
        pieces.append(y/math.sqrt(n));start+=n;remaining-=n
    return torch.cat(pieces,dim=-1)


def signs(shape,seed):
    gen=torch.Generator(device='cpu');gen.manual_seed(seed)
    # Attention canonical layout is [slots, local_heads, channels].
    target=(1,shape[-2],shape[-1]) if len(shape)==3 else (shape[-1],)
    return torch.randint(0,2,target,generator=gen,dtype=torch.int8).float()*2-1


def seed_for(entry):
    nums=re.findall(r'\d+',entry['name'])
    layer=int(nums[0]) if nums else 0
    return 0xC0FEBABE^(layer<<16)^(1 if entry.get('role')=='v' else 0)


def pack4(q):
    flat=q.reshape(-1).to(torch.uint8)
    if flat.numel()%2:flat=torch.cat([flat,torch.zeros(1,dtype=torch.uint8)])
    return flat[0::2]|(flat[1::2]<<4)


def unpack4(q,n):
    out=torch.empty(q.numel()*2,dtype=torch.uint8)
    out[0::2]=q&15;out[1::2]=q>>4
    return out[:n]


def group_rows(x,size):
    flat=x.reshape(-1)
    pad=(-flat.numel())%size
    if pad:flat=torch.nn.functional.pad(flat,(0,pad))
    return flat.reshape(-1,size)


def quantize(value,method,entry,calibration):
    profile = method if isinstance(method, Profile) else resolve(method)
    linear = entry['kind'] == 'linear'
    quantizer = profile.linear if linear else profile.attention
    meta = {'shape': list(value.shape), 'dtype': str(value.dtype).split('.')[-1],
            'n': value.numel()}
    if quantizer == 'raw' or entry.get('role') == 'aux' or not value.is_floating_point():
        return {'algorithm': 'raw', 'data': value, 'meta': meta}
    x = value.float()
    if profile.transform == 'hadamard':
        seed = seed_for(entry)
        x = fwht(x * signs(x.shape, seed))
        meta['rht_seed'] = seed  # KVS1 historical field
    alg = quantizer.split('_', 1)[0]
    if alg in ('fp8','fp4','int4'):
        group=128 if alg=='fp8' else (64 if alg=='int4' else 32)
        rows=group_rows(x,group);meta['group']=group
        if alg=='fp8':
            scale=(rows.abs().amax(-1,keepdim=True)/448).clamp_min(1e-30)
            codes=(rows/scale).clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8)
            return {'algorithm':alg,'data':codes,'scale':scale,'meta':meta}
        if alg=='fp4':
            scale=(rows.abs().amax(-1,keepdim=True)/6).clamp_min(1e-30)
            y=rows/scale
            # E2M1 magnitudes, midpoint ties choose the lower magnitude.
            levels=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
            boundaries=(levels[:-1]+levels[1:])/2
            codes=torch.bucketize(y.abs().contiguous(),boundaries).to(torch.uint8)|(y.lt(0).to(torch.uint8)<<3)
            return {'algorithm':alg,'data':pack4(codes),'scale':scale,'meta':meta}
        offset=rows.amin(-1,keepdim=True)
        scale=((rows.amax(-1,keepdim=True)-offset)/15).clamp_min(1e-30)
        codes=((rows-offset)/scale).round().clamp(0,15).to(torch.uint8)
        return {'algorithm':alg,'data':pack4(codes),'scale':scale,'offset':offset,'meta':meta}
    # KVServe-style K/channel and V/token affine quantization, adapted to the
    # actual tensor shape. Channel ranges are estimated from this request's
    # valid states, not inherited from a different model.
    axis = -1
    role = entry.get('role')
    if not linear and role in ('k', 'v') and x.ndim == 3:
        k_axis, v_axis = profile.kv_axis.split('_')
        axis = 0 if (k_axis if role == 'k' else v_axis) == 'channel' else -1
    if linear and profile.state_axis == 'tensor':
        axis = tuple(range(x.ndim))
    low = x.amin(dim=axis, keepdim=True)
    high = x.amax(dim=axis, keepdim=True)
    levels = 16
    if quantizer == 'mixhq_component16_8':
        key = entry['name']+'|'+entry.get('role',entry['kind'])+'|'+str(entry.get('state_index',''))
        levels = calibration.get('levels', {}).get(key, 16)
        if levels not in (8, 16):
            raise ValueError(f"Invalid calibrated level {levels} for {key}")
    scale=((high-low).clamp_min(1e-5)/(levels-1))
    # Reference uses clamp(0,max_value), although mathematical max is levels-1.
    codes=((x-low)/scale).round().clamp(0,levels-1).to(torch.uint8)
    return {'algorithm':'mixhq_affine','data':pack4(codes),'scale':scale,'offset':low,
            'levels':levels,'meta':meta}


def dequantize(encoded):
    meta=encoded['meta'];alg=encoded['algorithm'];dtype=getattr(torch,meta['dtype'])
    if alg=='raw':return encoded['data'].clone()
    if alg=='fp8':
        y=encoded['data'].view(torch.float8_e4m3fn).float()*encoded['scale']
        x=y.reshape(-1)[:meta['n']].reshape(meta['shape'])
    elif alg in ('fp4','int4'):
        rows=encoded['scale'].numel();group=meta['group']
        codes=unpack4(encoded['data'],rows*group).reshape(rows,group)
        if alg=='fp4':
            table=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.])
            y=table[(codes&7).long()]*(1-2*(codes>>3).float())*encoded['scale']
        else:y=codes.float()*encoded['scale']+encoded['offset']
        x=y.reshape(-1)[:meta['n']].reshape(meta['shape'])
    elif alg in ('kvserve', 'mixhq_affine'):
        q=unpack4(encoded['data'],meta['n']).reshape(meta['shape'])
        x=q.float()*encoded['scale']+encoded['offset']
    else:
        raise ValueError(f'Unknown KVS1 quantizer {alg!r}')
    if 'rht_seed' in meta:
        x=fwht(x)*signs(x.shape,meta['rht_seed'])
    return x.to(dtype)


def serialize_snapshot(payload, method, calibration=None):
    profile = resolve(method)
    converted = {k: v for k, v in payload.items() if k != 'entries'}
    converted['method'] = replace(profile, codec='none').method if method.startswith('tune1__') else method
    converted['entries'] = []
    for entry in payload['entries']:
        header = {k: v for k, v in entry.items() if k != 'data'}
        quant = quantize(entry['data'], profile, entry, calibration or {})
        converted['entries'].append({**header, 'encoded': quant})
    stream = io.BytesIO()
    torch.save(converted, stream)
    return stream.getvalue()


def pack_snapshot(raw, codec):
    if codec == 'none':
        return b'KVS1N' + raw
    if codec in ('zstd1', 'zstd3'):
        import zstandard
        return b'KVS1Z' + zstandard.ZstdCompressor(level=int(codec[-1]), threads=0).compress(raw)
    raise ValueError(f'Unknown lossless codec {codec!r}')


def encode_snapshot(payload, method, calibration=None):
    return pack_snapshot(serialize_snapshot(payload, method, calibration), resolve(method).codec)


def unpack_snapshot(blob):
    if blob[:5] not in (b'KVS1Z', b'KVS1N'):
        raise ValueError('Invalid KVS1 container or codec tag')
    body = blob[5:]
    if blob[4:5] == b'Z':
        import zstandard
        return zstandard.ZstdDecompressor().decompress(body)
    return body


def decode_snapshot(blob):
    return deserialize_snapshot(unpack_snapshot(blob))


def deserialize_snapshot(raw):
    payload=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
    entries=[]
    for entry in payload['entries']:
        header={k:v for k,v in entry.items() if k!='encoded'}
        entries.append({**header,'data':dequantize(entry['encoded'])})
    return {**payload,'entries':entries}


def errors(original,restored):
    sums={}
    for a,b in zip(original['entries'],restored['entries']):
        key='aux' if a.get('role')=='aux' else a['kind']
        row=sums.setdefault(key,{'n':0,'sse':0.,'energy':0.,'max_abs':0.,'exact':True})
        if key=='aux':
            assert torch.equal(a['data'].view(torch.uint8),b['data'].view(torch.uint8))
            continue
        x=a['data'].float();y=b['data'].float();assert torch.isfinite(y).all()
        delta=x-y
        row['n']+=x.numel();row['sse']+=delta.square().sum().item();row['energy']+=x.square().sum().item()
        row['max_abs']=max(row['max_abs'],delta.abs().max().item())
        row['exact']=row['exact'] and torch.equal(a['data'],b['data'])
    for row in sums.values():
        row['nrmse']=math.sqrt(row['sse']/max(row['energy'],1e-30))
        row['mse']=row['sse']/max(row['n'],1)
    return sums
