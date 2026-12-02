"""Experiment-only controls applied after all cache workers have drained.

No format/quantization changes. A sealed prefix excludes later suffix cache hits.
"""
import json,hashlib,re
from pathlib import Path
from collections import OrderedDict

def set_encode_groups(encoder,groups):
    if type(groups)!=int or groups not in (2,4,8):raise ValueError('Invalid encode groups')
    layout=encoder.layout;encoder.groups=groups
    encoder.first_tiles=(layout.cpu_metadata[0][2]+128*groups-1)//(128*groups)
    encoder.second_tiles=(layout.cpu_metadata[layout.first_parts][2]+128*groups-1)//(128*groups)
    encoder.work=layout.first_parts*encoder.first_tiles+(layout.parts-layout.first_parts)*encoder.second_tiles

def set_restore_tile(decoder,tile):
    if type(tile)!=int or tile not in (256,512,1024):raise ValueError('Invalid restore tile')
    decoder.tile=tile
    decoder.first_tiles=(decoder.cpu_metadata[0][2]+2*tile-1)//(2*tile)
    decoder.second_tiles=(decoder.cpu_metadata[decoder.first_parts][2]+2*tile-1)//(2*tile)
    decoder.work_tiles=decoder.first_parts*decoder.first_tiles+(decoder.parts-decoder.first_parts)*decoder.second_tiles
    for key,(meta,first,_) in list(decoder.layer_metadata.items()):
        decoder.layer_metadata[key]=(meta,first,first*decoder.first_tiles+(meta.shape[0]-first)*decoder.second_tiles)

class HBMRuntimeControl:
    def __init__(self,path='/control/hbm-runtime.json'):
        self.path=Path(path);self.case=None;self.prefix=None;self.fingerprint=None;self.last_config=None;self.namespace=None
    def apply(self,owner):
        path=self.path
        if not path.exists():return
        cfg=json.loads(path.read_text())
        allowed={'case_id','seal_prefix','restore_prefix','early_state','entry_chunk','vector_descriptors','batch_copy','copy_tile','defer_publish','fuse_qsa','encode_groups','restore_tile','layer_window','namespace_sha256'}
        if set(cfg)-allowed:raise ValueError('Unknown runtime control fields')
        case=cfg.get('case_id')
        if not isinstance(case,str) or not re.fullmatch('[a-zA-Z0-9_-]{1,96}',case):raise ValueError('Invalid runtime case')
        if case==self.case:
            if cfg!=self.last_config:raise RuntimeError('Changed runtime configuration reused a case ID')
            return
        if owner.failed:raise RuntimeError('Cannot reuse poisoned cache')
        if cfg.get('seal_prefix') or cfg.get('restore_prefix'):
            namespace=cfg.get('namespace_sha256')
            if not isinstance(namespace,str) or not re.fullmatch('[0-9a-f]{64}',namespace):raise ValueError('Missing cache namespace fingerprint')
            if self.namespace is not None and namespace!=self.namespace:raise RuntimeError('Prefix namespace changed')
        for key in ('seal_prefix','restore_prefix','early_state','vector_descriptors','batch_copy','defer_publish','fuse_qsa'):
            if key in cfg and type(cfg[key])!=bool:raise ValueError('Runtime booleans must be explicit')
        for key,values in {'entry_chunk':(0,32,64,128,256,512,1024),'copy_tile':(1024,4096,16384),'encode_groups':(2,4,8),'restore_tile':(256,512,1024),'layer_window':(1,4,8,12,48)}.items():
            if key in cfg and (type(cfg[key])!=int or cfg[key] not in values):raise ValueError('Invalid runtime geometry '+key)
        arena=owner.hbm
        with arena.lock:
            if arena.reservations or owner.leases.requests:raise RuntimeError('Cannot reconfigure in-flight cache work')
            if cfg.get('seal_prefix',False):
                if self.prefix is not None:raise RuntimeError('Prefix already sealed')
                if not arena.entries:raise RuntimeError('Cannot seal an empty cache')
                self.prefix=OrderedDict(arena.entries);self.namespace=namespace
                raw=json.dumps(list(self.prefix.items()),separators=(',',':')).encode()
                self.fingerprint=hashlib.sha256(raw).hexdigest()
                owner._event('hbm_prefix_sealed',case_id=case,objects=len(self.prefix),payload_bytes=sum(v[2] for v in self.prefix.values()),metadata_sha256=self.fingerprint,namespace_sha256=self.namespace)
            if cfg.get('restore_prefix',False):
                if self.prefix is None:raise RuntimeError('Prefix has not been sealed')
                if any(arena.entries.get(k)!=v for k,v in self.prefix.items()):raise RuntimeError('Sealed prefix evicted or replaced; regenerate it')
                extras=[key for key in arena.entries if key not in self.prefix]
                for key in extras:
                    off,count,_=arena.entries.pop(key);arena.release(off,count)
                arena.entries=OrderedDict(self.prefix)
                if arena.total_free+sum(v[1] for v in arena.entries.values())!=arena.buffer.numel():raise RuntimeError('HBM accounting mismatch after prefix reset')
                owner._event('hbm_prefix_reused',case_id=case,removed_suffix_objects=len(extras),objects=len(self.prefix),metadata_sha256=self.fingerprint,namespace_sha256=self.namespace)
        codec=owner.restore_codecs['kv'].inner
        if 'early_state' in cfg:owner.lc_early_state=cfg['early_state']
        if 'entry_chunk' in cfg:codec.layer_entry_chunk=cfg['entry_chunk']
        if 'vector_descriptors' in cfg:codec.vector_descriptors=cfg['vector_descriptors']
        if 'layer_window' in cfg:owner.lc_layer_window=cfg['layer_window']
        if 'defer_publish' in cfg:owner.lc_defer_publish=cfg['defer_publish']
        if 'copy_tile' in cfg:owner.lc_bulk_copy_impl.block=cfg['copy_tile']
        if 'batch_copy' in cfg:owner.lc_bulk_copy=owner.lc_bulk_copy_impl if cfg['batch_copy'] else None
        if 'fuse_qsa' in cfg:
            codec.fuse_qsa=cfg['fuse_qsa'];codec.layer_fn=owner.lc_layer_functions[codec.fuse_qsa]
        if 'encode_groups' in cfg:set_encode_groups(owner.arena_encoders['state'],cfg['encode_groups'])
        if 'restore_tile' in cfg:set_restore_tile(owner.direct['state'],cfg['restore_tile'])
        self.case=case;self.last_config=cfg.copy()
        owner._event('hbm_runtime_config',config=cfg,prefix_metadata_sha256=self.fingerprint,charged_bytes=owner.charged_bytes,budget=12<<30)
