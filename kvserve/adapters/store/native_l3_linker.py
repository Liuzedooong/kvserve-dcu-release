"""KVServe UnifiedCache direct-linker using native Mooncake GPU-pointer APIs.

The fixed-HBM experiment retains its single-budget resident arena and LRU.
Only the SSD experiment connects to external Mooncake storage.
"""
import os,time
from pathlib import Path
from collections import deque
import torch
import parent_completed
from native_mooncake_io import NativeMooncakeIO
from qwen38_linker import Qwen38Linker as OptimizedLinker
from direct_raw_restore import DirectRawRestore
from qwen_mixhq_profile import MIXHQ_PROFILE

if os.environ.get('KVSERVE_CACHE_TIER')=='cpu':
    from cpu_memory_io import CPUMemoryIO
    parent_completed.SSDIO=CPUMemoryIO
else:parent_completed.SSDIO=NativeMooncakeIO
from grouped_storage_io import grouped_backend
parent_completed.SSDIO=grouped_backend(parent_completed.SSDIO)

class NativeL3Linker(OptimizedLinker):
    def __init__(self,*args,**kwargs):
        if os.environ.get('KVSERVE_BENEFIT_SCENE')!='ssd':raise ValueError('selected153 supports SSD and HBM+CPU offload; legacy HBM-only arena is not this scenario')
        if os.environ.get("KVSERVE_CACHE_TIER")=="cpu":os.environ.setdefault("KVSERVE_LOCAL_SSD","/cpu-cache-interface-unused")
        if os.environ.get('KVSERVE_BENEFIT_ARM')=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
            # TransportLocality runs before the parent sets its device. Resolve
            # this rank's actual KV device first; never bind both TP ranks to HCU4.
            params=args[1] if len(args)>1 else kwargs['params']
            device=params.token_to_kv_pool_allocator.get_kvcache().full_kv_pool.k_buffer[0].device
            torch.cuda.set_device(device)
        super().__init__(*args,**kwargs)
        if self.scene=='ssd':
            for wire in self.wire.values():self.ssd.register(wire)
            for banks in self.receive.values():
                for wire in banks:self.ssd.register(wire)
            self._event('cpu_codec_bound' if os.environ.get('KVSERVE_CACHE_TIER')=='cpu' else 'native_l3_codec_bound',source_gpu=True,destination_gpu=True,
                codec_profile=self.arm,uses_native_mooncake_store=os.environ.get('KVSERVE_CACHE_TIER')!='cpu',no_sglang_l2=True)

    def _build_followup(self,server_args,groups,full_ids,state_ids):
        if self.scene!='ssd':
            result=super()._build_followup(server_args,groups,full_ids,state_ids)
            if self.arm=='int4' and os.environ.get('KVSERVE_HBM_RUNTIME_CONFIG','0')=='1':
                from hbm_runtime_control import HBMRuntimeControl
                self.hbm_runtime=HBMRuntimeControl()
            if self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
                self.widths['kv']=32
                self.lc_defer_publish=os.environ.get('KVSERVE_LC_DEFER_PUBLISH','0')=='1'
                self.lc_bulk_copy=None;self.lc_bulk_copy_impl=None
                runtime_enabled=os.environ.get('KVSERVE_HBM_RUNTIME_CONFIG','0')=='1'
                if runtime_enabled or os.environ.get('KVSERVE_LC_BATCH_COPY','0')=='1':
                    from variable_hbm_copy import VariableHBMCopy
                    self.lc_bulk_copy_impl=VariableHBMCopy(self.encode_stream,int(os.environ.get('KVSERVE_LC_COPY_TILE','4096')))
                    self.lc_bulk_copy=self.lc_bulk_copy_impl if os.environ.get('KVSERVE_LC_BATCH_COPY','0')=='1' else None
                    private=torch.empty(4096,dtype=torch.uint8,device=self.device)
                    saved_tile=self.lc_bulk_copy_impl.block
                    for tile in ((1024,4096,16384) if runtime_enabled else (saved_tile,)):
                        self.lc_bulk_copy_impl.block=tile
                        self.lc_bulk_copy_impl.copy(self.wire['kv'],private,[(0,0,64)]).synchronize()
                    self.lc_bulk_copy_impl.block=saved_tile
                    del private
                self.lc_layer_window=int(os.environ.get('KVSERVE_LC_HBM_LAYER_WINDOW','4'))
                self.lc_early_state=os.environ.get('KVSERVE_LC_EARLY_STATE','0')=='1'
                if self.lc_layer_window not in (0,1,4,8,12,48):raise ValueError('Unsupported LC layer window')
                if self.lc_layer_window:
                    if full_ids!=list(range(3,48,4)):raise ValueError('LC FULL layer mapping')
                    self.direct['kv']=self.restore_codecs['kv'].inner
                    self.direct['state'].configure_layers(state_ids)
                    self.direct['state'].configure_windows()
                    # Compile the production grouped shape using private outputs.
                    self.direct['state'].warm_layer_windows=[tuple(l for l in range(self.lc_layer_window) if l in state_ids)]
                    self.layerwise=True
                self.hbm_runtime=None
                if runtime_enabled:
                    from hbm_runtime_control import HBMRuntimeControl
                    codec=self.restore_codecs['kv'].inner
                    self.lc_layer_functions={fused:codec.bind_layer_restore(fused) for fused in (False,True)}
                    self.hbm_runtime=HBMRuntimeControl()
                    self.direct['state'].warm_layer_windows=[(0,),tuple(state_ids[:3]),tuple(state_ids[:6]),tuple(state_ids[:9]),tuple(state_ids)]
                self._event('lc67_hbm_bound',variable_resident_lengths=True,encode_batch=32,no_external_io=True,direct_resident_decode=True,per_page_wire_copy=False,layerwise=self.layerwise,layer_window=self.lc_layer_window,early_state=self.lc_early_state)
            return result
        self.gpu_index_mode=False;self.ssd_projected=False
        self.followup_full_ids=full_ids;self.followup_state_ids=state_ids
        self.encode_widths=dict(self.widths)
        if self.arm=='raw':
            for name in ('kv','state'):self.direct[name]=DirectRawRestore(self.restore_codecs[name],self.stream)
        if self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
            from lc67_codec import LAYERS
            if full_ids!=LAYERS:raise ValueError(('LC67 FULL layer mapping mismatch',full_ids))
            self.direct['kv']=self.restore_codecs['kv'].inner
            self.direct['state']=self.restore_codecs['state'].inner
            self._event('lc67_runtime_bound',backend=self.direct['kv'].backend,mixhq_profile=MIXHQ_PROFILE,kv_head=self.direct['kv'].kv_head,mixhq_levels=self.direct['kv'].levels,full_layers=12,head_dim=256,k_group_tokens=256,v_group_features=256,lc_flags=1663,restore_mode=4,encode_page_batch=32,value_groups8_specialization=True,variable_native_object_lengths=True,parallel_front_lc_branches=False,selected153=True,hadamard=False,shared_k_metadata=True,coherent_native_completion=True,interleaved_restore=True,k_direct_paged_input=True,v_direct_paged_input=True,full_cache_dtype='fp8_e5m2',gpu_max_hw_queues=os.environ.get('GPU_MAX_HW_QUEUES'),numa_transport=os.environ.get('KVSERVE_NUMA_TRANSPORT'))
        read_width=int(os.environ.get('KVSERVE_SSD_KV_WIDTH','8'))
        if read_width not in (8,16,32,64,128):raise ValueError('Unsupported native SSD receive width')
        kv_depth=int(os.environ.get('KVSERVE_NATIVE_KV_DEPTH',str(self.receive_depth)))
        if kv_depth not in (2,3,4):raise ValueError('Native KV depth must be 2..4')
        if read_width!=8 or kv_depth!=self.receive_depth:
            if 'kv' not in self.direct:raise ValueError('Native wide reads require direct KV decoder')
            self.widths['kv']=read_width
            reusable=self.restore_wire['kv'] if self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67' and self.restore_wire['kv'].shape[0]==read_width else None
            self.receive['kv']=([reusable] if reusable is not None else [])+[torch.empty((read_width,self.codecs['kv'].payload_bytes),dtype=torch.uint8,device=self.device) for _ in range(kv_depth-(reusable is not None))]
        self.native_recycle_async=os.environ.get('KVSERVE_NATIVE_RECYCLE_ASYNC','0')=='1'
        self._event('native_receive_config',kv_width=read_width,kv_depth=kv_depth,state_depth=self.receive_depth,
                    recycle_async=self.native_recycle_async,
                    receive_bytes=sum(w.nbytes for ws in self.receive.values() for w in ws))


    def _put_lc_hbm(self,name,keys,rows):
        if getattr(self,'lc_bulk_copy',None) is None and not getattr(self,'lc_defer_publish',False):
            return self._put_lc_hbm_legacy(name,keys,rows)
        if len(keys)!=len(rows):raise ValueError('LC HBM keys/rows mismatch')
        unique={}
        for k,row,exists in zip(keys,rows,self._exists(name,keys)):
            if not exists:unique.setdefault(k,row)
        pending=list(unique.items());saved=0;c=self.codecs[name];wire=self.wire[name]
        waiting={};waiting_event=None
        for first in range(0,len(pending),32):
            batch=pending[first:first+32];reserved={}
            try:
                c.enqueue_encode(wire,[row for _,row in batch])
                lengths=c.inner.encoded_lengths(len(batch))
                # The next encode is ordered after the preceding packet copy.
                # Explicitly wait its copy event before publishing arena ownership.
                if waiting:
                    waiting_event.synchronize();self.hbm.publish(waiting)
                    saved+=len(waiting);waiting={};waiting_event=None
                for (key,_),size in zip(batch,lengths):
                    reserved.update(self.hbm.reserve_many([self._key(name,key)],size))
                entries=[(slot,reserved[self._key(name,key)][0],size) for slot,((key,_),size) in enumerate(zip(batch,lengths))]
                bulk=getattr(self,'lc_bulk_copy',None)
                if bulk is not None:ready=bulk.copy(wire,self.hbm.buffer,entries)
                else:
                    with torch.cuda.stream(self.encode_stream):
                        for slot,off,size in entries:self.hbm.buffer[off:off+size].copy_(wire[slot,:size])
                        ready=torch.cuda.Event();ready.record(self.encode_stream)
                if getattr(self,'lc_defer_publish',False):waiting=reserved;waiting_event=ready
                else:
                    ready.synchronize();self.hbm.publish(reserved);saved+=len(batch)
            except BaseException:
                self._fence(self.encode_stream);self.hbm.rollback(reserved);self.hbm.rollback(waiting);raise
        if waiting:
            try:waiting_event.synchronize();self.hbm.publish(waiting);saved+=len(waiting)
            except BaseException:
                self._fence(self.encode_stream);self.hbm.rollback(waiting);raise

        return saved,0

    def _put_lc_hbm_legacy(self,name,keys,rows):
        if len(keys)!=len(rows):raise ValueError('LC HBM keys/rows mismatch')
        unique={}
        for k,row,exists in zip(keys,rows,self._exists(name,keys)):
            if not exists:unique.setdefault(k,row)
        pending=list(unique.items());saved=0;c=self.codecs[name];wire=self.wire[name]
        for first in range(0,len(pending),32):
            batch=pending[first:first+32];reserved={}
            try:
                c.enqueue_encode(wire,[row for _,row in batch])
                lengths=c.inner.encoded_lengths(len(batch))
                for (key,_),size in zip(batch,lengths):
                    reserved.update(self.hbm.reserve_many([self._key(name,key)],size))
                with torch.cuda.stream(self.encode_stream):
                    for slot,((key,_),size) in enumerate(zip(batch,lengths)):
                        off=reserved[self._key(name,key)][0]
                        self.hbm.buffer[off:off+size].copy_(wire[slot,:size])
                self.encode_stream.synchronize()
                self.hbm.publish(reserved);saved+=len(batch)
            except BaseException:
                self._fence(self.encode_stream);self.hbm.rollback(reserved);raise
        return saved,0

    def _put(self,name,keys,rows):
        if self.scene=='hbm' and name=='kv' and self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
            return self._put_lc_hbm(name,keys,rows)
        if self.scene!='ssd':return super()._put(name,keys,rows)
        assert len(keys)==len(rows)
        found=self._exists(name,keys);unique={}
        for k,r,exists in zip(keys,rows,found):
            if not exists:unique.setdefault(k,r)
        pending=list(unique.items());wire=self.wire[name];width=wire.shape[0];saved=0
        for first in range(0,len(pending),width):
            batch=pending[first:first+width]
            with self.timings.span('encode_wire',self.encode_stream,object_kind=name,objects=len(batch)):
                self.codecs[name].enqueue_encode(wire,[r for _,r in batch])
            codec=self.codecs[name].inner
            if (getattr(codec,'transport_requires_stream_fence',False)
                    or not getattr(codec,'synchronous_encoded_lengths',False)):
                self.encode_stream.synchronize()
            lengths=self.codecs[name].inner.encoded_lengths(len(batch)) if hasattr(self.codecs[name].inner,'encoded_lengths') else None
            saved+=self.ssd.put_gpu(name,[self._key(name,k) for k,_ in batch],wire,lengths)
        if name=='kv' and self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
            self._event('lc67_encode_complete',objects=saved,backend=self.codecs[name].backend,encode_calls=self.codecs[name].inner.calls)
        return saved,0

    def _restore_layered(self,combined,index):
        if not (self.scene=='hbm' and self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67'):
            return super()._restore_layered(combined,index)
        codec=self.restore_codecs['kv'].inner
        keys,targets=combined['kv'];kv_plan=None
        if keys:
            entries=self.hbm.snapshot([self._key('kv',k) for k in keys])
            triples=[(off,size,row) for (off,aligned,size),rows in zip(entries,targets) for row in rows]
            kv_plan=codec.prepare_resident_layers(self.hbm.buffer,triples)
        keys,targets=combined['state'];state_plans=[]
        if keys:
            decoder=self.direct['state'];entries=self.hbm.snapshot([self._key('state',k) for k in keys])
            if any(size!=decoder.payload_bytes for off,aligned,size in entries):raise ValueError('State packet geometry')
            pairs=decoder.validate(self.hbm.buffer,[(off,row) for (off,aligned,size),rows in zip(entries,targets) for row in rows])
            if len(pairs)>16384:raise ValueError('State layer descriptor capacity')
            state_plans=[(decoder.upload_pairs(pairs[i:i+8192]),min(8192,len(pairs)-i)) for i in range(0,len(pairs),8192)]
        for start in range(0,48,self.lc_layer_window):
            end=min(start+self.lc_layer_window,48)
            states=tuple(l for l in range(start,end) if self.layer_kind[l]=='state')
            if states:
                layer=states[0] if len(states)==1 else states
                for pairs,count in state_plans:self.direct['state'].launch_pairs(self.hbm.buffer,pairs,count,layer)
                if self.lc_early_state:
                    state_ready=torch.cuda.Event();state_ready.record(self.stream)
                    for physical in states:self.layer_done_counter.complete_event(index,physical,state_ready)
            full=[l//4 for l in range(start,end) if self.layer_kind[l]=='kv']
            if full and kv_plan:codec.launch_resident_layers(self.hbm.buffer,kv_plan,full[0],len(full))
            event=torch.cuda.Event();event.record(self.stream)
            for layer in range(start,end):
                if not (self.lc_early_state and layer in states):self.layer_done_counter.complete_event(index,layer,event)
        codec.check_error()
        self._event('lc67_hbm_layered_complete',batch=index,layer_window=self.lc_layer_window,full_layers=12,state_layers=36,frame_error=0)

    def _restore_groups(self,groups):
        if self.scene=='hbm' and self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
            codec=self.restore_codecs['kv'].inner;objects=0;calls=0
            for name,keys,targets in groups:
                if name!='kv':super()._restore_groups([(name,keys,targets)]);continue
                if len(keys)!=len(targets):raise ValueError('LC resident keys/targets mismatch')
                entries=self.hbm.snapshot([self._key(name,k) for k in keys])
                triples=[(off,size,row) for (off,aligned,size),rows in zip(entries,targets) for row in rows]
                for first in range(0,len(triples),8192):
                    with self.timings.span('lc67_hbm_direct_restore',self.stream,objects=len(triples[first:first+8192])):
                        codec.restore_resident(self.hbm.buffer,triples[first:first+8192])
                    calls+=1
                objects+=len(keys)
            codec.check_error()
            self._event('lc67_hbm_direct_restore_complete',objects=objects,launch_batches=calls,per_page_wire_copies=0,frame_error=0)
            return
        if self.scene!='ssd':return super()._restore_groups(groups)
        from native_restore_pipeline import restore_groups
        restore_groups(self,groups,self.native_recycle_async)
        if self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67':
            self.direct['kv'].check_error()
            self._event('lc67_decode_complete',backend=self.direct['kv'].backend,decode_calls=self.direct['kv'].decode_calls,frame_error=0)

    def _actual_payload(self,name,keys):
        if self.scene=='ssd':
            b=self.ssd.backends[name]
            with b.lock:return sum(b.index[self._key(name,k)][1] for k in keys)
        if self.hbm:
            with self.hbm.lock:return sum(self.hbm.entries[self._key(name,k)][2] for k in keys)
        return len(keys)*self.codecs[name].payload_bytes

    def reset(self):
        super().reset()
        controller=getattr(self,'hbm_runtime',None)
        if controller is not None:controller.apply(self)
        scatter=getattr(self,'qsa_scatter',None)
        if scatter is not None:scatter.apply()
        deferred=getattr(self,'deferred_indices',None)
        if deferred is not None:deferred.apply()
        # Drain first, then enforce disk-only restore before every SSD wave.
        if self.scene=='ssd' and Path('/control/seal-native-ssd').is_file():self.ssd.seal_disk()
