"""Qwen state/I/O compatibility for the pinned vendor linker, with no model tuning.

The vendor linker, its scheduling, layer waits, batches and graph implementation
are unchanged. Only unsupported hybrid pool descriptions and the missing bounded
CPU storage backend are supplied here. API timestamps are measurement hooks.
"""
import ctypes,json,os,threading,time
from collections import OrderedDict,Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import torch
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry,DevicePoolGroup
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
import sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker as vendor

class Log:
    def __init__(self):
        self.rank=torch.distributed.get_rank();self.lock=threading.RLock()
        self.file=open(f'/tmp/qwen38-benefit-rank{self.rank}.jsonl','a',buffering=1)
    def __call__(self,event,**kw):
        with self.lock:self.file.write(json.dumps(dict(event=event,rank=self.rank,time_ns=time.monotonic_ns(),**kw))+'\n')

class Group(DevicePoolGroup):
    def resolve_transfers(self,*args,**kw):
        transfers=super().resolve_transfers(*args,**kw)
        # Native radix owns a tree checkpoint and a private request state.
        # Both need the same trailing object. No checkpoint may be omitted.
        return [replace(t,keys=t.keys*len(t.host_indices))
                if t.name==PoolName.MAMBA and t.host_indices is not None and len(t.keys)==1 and len(t.host_indices)>1
                else t for t in transfers]

def pool_group(*,kvcache,page_size,params,components):
    full=kvcache.full_kv_pool;req=params.req_to_token_pool;m=req.mamba_pool
    if not getattr(req,'_store_ple_wait_installed',False):
        original=req.get_ngram_context
        def get_context(*args,**kwargs):
            counter=req.layer_transfer_counter
            if counter is not None:counter.wait_until(0)
            return original(*args,**kwargs)
        req.get_ngram_context=get_context;req._store_ple_wait_installed=True
    qsa=[x.view(full.k_buffer[0].shape[0],-1) for x in kvcache.qsa_compressed_k_buffer_pool]
    kv_components=[full.k_buffer,full.v_buffer,qsa]
    shadow=getattr(kvcache,'qsa_compressed_fp8_k_buffer_pool',[])
    if shadow:kv_components.append(shadow)
    kv=DevicePoolEntry(name=PoolName.KV,indices_from_pool=PoolName.KV,device_pool=full,
        components=kv_components,layer_mapping=dict(kvcache.full_attention_layer_id_mapping),page_size=page_size,rows_are_pages=True)
    temporal=list(m.mamba_cache.temporal.unbind())
    conv=[t[i] for t in m.mamba_cache.conv for i in range(len(temporal))]
    state=temporal+conv
    mapping={gid:[lid+offset for offset in range(0,len(state),len(temporal))] for gid,lid in req.mamba_map.items()}
    side=[]
    if req.ngram_pool.enabled:side.append(req.ngram_pool.context)
    if req.short_conv_pool.enabled:side.extend(req.short_conv_pool.conv_state.unbind())
    # These slot-indexed side states must be ready before the first layer.
    early=min(mapping);mapping[early]+=list(range(len(state),len(state)+len(side)));state+=side
    mb=DevicePoolEntry(name=PoolName.MAMBA,indices_from_pool=PoolName.MAMBA,device_pool=m,
        components=[state],layer_mapping=mapping,page_size=1,rows_are_pages=True)
    group=Group([kv,mb],48,page_size);group.ple_tensors=side
    return group

class CPUStore:
    """Synchronous correctness backend. No LC arena, copy fusion or pipelining."""
    def __init__(self,event):
        self.event=event;self.device=torch.cuda.current_device();self.cap=16<<30;self.used=0;self.entries=OrderedDict();self.leased=Counter()
        self.lock=threading.RLock();self.hip=ctypes.CDLL('libamdhip64.so')
        self.hip.hipMemcpy.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t,ctypes.c_int]
        self.hip.hipMemcpy.restype=ctypes.c_int
        event('cpu_cache_bound',capacity_bytes=self.cap,pinned=True,rank_local=True,ssd_enabled=False,network_enabled=False,implementation='compat_sync_native_linker')
    def register_buffer(self,*args):return 0
    def unregister_buffer(self,*args):return 0
    def batch_is_exist(self,keys):
        with self.lock:return [int(k in self.entries) for k in keys]
    def batch_get_session_start(self,keys):
        with self.lock:
            result=[]
            for k in keys:
                ok=k in self.entries
                if ok:self.leased[k]+=1
                result.append(0 if ok else -1)
            return result
    def batch_get_session_refresh(self,keys):return [0 if k in self.entries else -1 for k in keys]
    def batch_get_session_end(self,keys):
        with self.lock:
            for k in keys:
                self.leased[k]-=1
                if self.leased[k]<=0:self.leased.pop(k,None)
        return [0]*len(keys)
    def batch_put_from_multi_buffers(self,keys,ptrs,sizes,*args):
        torch.cuda.set_device(self.device)
        start=time.monotonic_ns();total=0
        with self.lock:
            for k,pp,nn in zip(keys,ptrs,sizes):
                if k in self.entries:continue
                n=sum(nn);assert n<=self.cap
                while self.used+n>self.cap:
                    victim=next((v for v in self.entries if not self.leased[v]),None)
                    if victim is None:raise RuntimeError('CPU cache exhausted by live leases')
                    self.used-=self.entries.pop(victim).numel()
                t=torch.empty(n,dtype=torch.uint8,pin_memory=True);off=0
                for p,num in zip(pp,nn):
                    rc=self.hip.hipMemcpy(t.data_ptr()+off,int(p),int(num),2)
                    if rc:raise RuntimeError(('hipMemcpy D2H',rc))
                    off+=num
                self.entries[k]=t;self.used+=n;total+=n
        self.event('cpu_cache_put',objects=len(keys),payload_bytes=total,resident_bytes=self.used,start_ns=start,end_ns=time.monotonic_ns())
        return [0]*len(keys)
    def batch_put_from(self,keys,ptrs,sizes,*args):return self.batch_put_from_multi_buffers(keys,[[p] for p in ptrs],[[n] for n in sizes],*args)
    def batch_get_into_multi_buffer_ranges(self,keys,ptrs,sizes,offsets):
        torch.cuda.set_device(self.device)
        start=time.monotonic_ns();result=[]
        with self.lock:
            for k,pp,nn,oo in zip(keys,ptrs,sizes,offsets):
                t=self.entries[k];self.entries.move_to_end(k)
                for p,n,o in zip(pp,nn,oo):
                    assert 0<=o and o+n<=t.numel()
                    rc=self.hip.hipMemcpy(int(p),t.data_ptr()+int(o),int(n),1)
                    if rc:raise RuntimeError(('hipMemcpy H2D',rc))
                result.append(sum(nn))
        self.event('cpu_cache_read',objects=len(keys),payload_bytes=sum(result),start_ns=start,end_ns=time.monotonic_ns(),source_device='cpu',destination_device='cuda')
        return result
    def close(self):pass

class SSDStore:
    def __init__(self,event):
        from mooncake.store import MooncakeDistributedStore,ReplicateConfig,ObjectDataType
        self.event=event;self.rank=torch.distributed.get_rank();self.device=torch.cuda.current_device();self.keys=set();self.sealed=set();self.lock=threading.RLock()
        self.response_capacity=int(os.environ.get('MOONCAKE_OFFLOAD_LOCAL_BUFFER_SIZE_BYTES','268435456'))
        self.root=Path('/localssd/current')/('raw-rank'+str(self.rank));self.root.mkdir(parents=True,exist_ok=False)
        world=torch.distributed.get_world_size()
        base=int(os.environ.get('RAW_STORE_OWNER_BASE','28152'))
        hcas=os.environ.get('RAW_STORE_HCAS',','.join(['shca_2']*world)).split(',')
        if len(hcas)!=world:raise ValueError(('RAW Store HCA topology',hcas,world))
        self.memory_segments=[os.environ['RAW_STORE_HOST']+':'+str(base+i) for i in range(world)]
        self.owner=self.memory_segments[self.rank]
        self.inner=MooncakeDistributedStore()
        rc=self.inner.setup(dict(local_hostname=self.owner,metadata_server='http://'+os.environ['RAW_STORE_HOST']+':28195/metadata',master_server_addr=os.environ['RAW_STORE_HOST']+':28156',global_segment_size=8<<30,local_buffer_size=32<<20,protocol='rdma',rdma_devices=hcas[self.rank],enable_ssd_offload=True,ssd_offload_path=str(self.root)))
        if rc!=0:raise RuntimeError(('Mooncake setup',rc))
        self.config=ReplicateConfig();self.config.data_type=ObjectDataType.KVCACHE;self.config.preferred_segment=self.owner
        self.event('native_mooncake_ready',protocol='rdma',local_ssd=True,no_l2=True,memory_segment_bytes=8<<30,storage_path=str(self.root),owner=self.owner,rdma_device=hcas[self.rank])
    def __getattr__(self,name):return getattr(self.inner,name)
    def batch_put_from_multi_buffers(self,keys,ptrs,sizes,*args):
        torch.cuda.set_device(self.device)
        start=time.monotonic_ns();result=self.inner.batch_put_from_multi_buffers(keys,ptrs,sizes,self.config)
        with self.lock:self.keys.update(k for k,r in zip(keys,result) if r==0);self.sealed.difference_update(keys)
        self.event('native_l3_put',objects=len(keys),payload_bytes=sum(map(sum,sizes)),start_ns=start,end_ns=time.monotonic_ns())
        return result
    def batch_put_from(self,keys,ptrs,sizes,*args):return self.batch_put_from_multi_buffers(keys,[[p] for p in ptrs],[[n] for n in sizes],*args)
    def batch_get_into_multi_buffer_ranges(self,keys,ptrs,sizes,offsets):
        start=time.monotonic_ns();result=self.inner.batch_get_into_multi_buffer_ranges(keys,ptrs,sizes,offsets)
        self.event('native_l3_read',objects=len(keys),payload_bytes=sum(map(sum,sizes)),start_ns=start,end_ns=time.monotonic_ns(),disk_only_keys=sum(k in self.sealed for k in keys),destination_device='cuda')
        return result
    def batch_get_into_multi_buffers(self,keys,ptrs,sizes):
        torch.cuda.set_device(self.device)
        # The pinned SDK's configured response buffer is 256 MiB. Probes
        # establish that 512 native KV objects work, while 606/1024 overflow.
        # Use a conservative per-object capacity charge (next power of two),
        # rather than assuming payload bytes exhaustively describe SDK padding.
        # This is an API capacity guard, not a RAW read-pipeline optimization.
        result=[];first=0;charged=0
        for i,ss in enumerate(sizes):
            n=sum(ss);reserve=1<<(n-1).bit_length()
            if reserve>self.response_capacity:raise RuntimeError('One native RAW object exceeds the configured SDK response capacity')
            if charged+reserve>self.response_capacity:
                result+=self._native_get_chunk(keys[first:i],ptrs[first:i],sizes[first:i]);first=i;charged=0
            charged+=reserve
        if first<len(keys):result+=self._native_get_chunk(keys[first:],ptrs[first:],sizes[first:])
        return result
    def _native_get_chunk(self,keys,ptrs,sizes):
        start=time.monotonic_ns();result=self.inner.batch_get_into_multi_buffers(keys,ptrs,sizes);expected=list(map(sum,sizes))
        if list(result)!=expected:raise RuntimeError(('Native multi-buffer disk GET short read',dict(objects=len(keys),first_results=list(result)[:4],expected=expected[:4])))
        self.event('native_l3_read',objects=len(keys),payload_bytes=sum(expected),start_ns=start,end_ns=time.monotonic_ns(),disk_only_keys=sum(k in self.sealed for k in keys),destination_device='cuda',native_api='batch_get_into_multi_buffers',configured_sdk_response_capacity=self.response_capacity)
        return list(result)
    def seal_disk(self):
        keys=list(self.keys-self.sealed)
        if not keys:return
        pending=set(keys);start=time.monotonic()
        while pending:
            for off in range(0,len(keys),256):
                desc=self.inner.batch_get_replica_desc(keys[off:off+256])
                for k,reps in desc.items():
                    if any(x.is_local_disk_replica() and str(x.status).endswith('COMPLETE') for x in reps):pending.discard(k)
            if time.monotonic()-start>180:raise RuntimeError(('RAW SSD persist timeout',len(pending)))
            if pending:time.sleep(.25)
        time.sleep(.1)
        for off in range(0,len(keys),256):
            batch=keys[off:off+256]
            for segment in self.memory_segments:self.inner.batch_replica_clear(batch,segment)
            desc=self.inner.batch_get_replica_desc(batch)
            def bad(d):return [k for k in batch if k not in d or any(x.is_memory_replica() for x in d[k]) or not any(x.is_local_disk_replica() for x in d[k])]
            if bad(desc):
                time.sleep(12)
                for segment in self.memory_segments:self.inner.batch_replica_clear(batch,segment)
                if bad(self.inner.batch_get_replica_desc(batch)):raise RuntimeError('RAW memory replica remained before SSD read')
            self.sealed.update(batch)
        self.event('native_disk_barrier',keys=len(keys),sealed_total=len(self.sealed),memory_replicas=0,local_disk_replicas=len(keys),elapsed_s=time.monotonic()-start)

class Storage(MooncakeStore):
    def __init__(self,event,tier):
        self.store=CPUStore(event) if tier=='cpu' else SSDStore(event)
        self._use_group_semantics=False;self.enable_group_semantics=False
        self.config_prefix='raw_vendor_compat_noopt';self.is_mla_backend=False
        self.should_split_heads=False;self.pp_size=1;self.pp_rank=0;self.attn_cp_size=1;self.attn_cp_rank=0
        self.config=SimpleNamespace(protocol='rdma');self.enable_storage_metrics=False
    def _get_hybrid_page_component_keys(self,keys,transfer):
        # DevicePoolEntry is packed into one object, including every side state.
        return [str(k)+'_'+str(transfer.name)+'_'+self.mha_suffix for k in keys],1
    def close(self):self.store.close()

class RawStoreLinker(vendor.MooncakeDirectLinker):
    def __init__(self,server_args,params,*,components):
        event=self.raw_event=Log();tier=self.raw_tier=os.environ['RAW_STORE_TIER']
        vendor.resolve_hybrid_device_pool_group=pool_group
        super().__init__(server_args,params,components=components,storage=Storage(event,tier))
        params.req_to_token_pool.register_layer_transfer_counter(self.layer_done_counter)
        buffers=[t for e in self.pool_group.entries for t in e.kv_buffer]
        unique={t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in buffers}
        active=sum(unique.values());assert active<12<<30,(active,12<<30)
        kv=params.token_to_kv_pool_allocator.get_kvcache()
        ple=self.pool_group.ple_tensors;assert ple,'Qwen PLE must not be omitted'
        event('bound',scene='ssd' if tier=='ssd' else 'hbm_cpu_offload',arm='raw',baseline='vendor_compat_noopt',active_bytes=active,charged_bytes=active,budget=12<<30,main_layers=len(kv.full_kv_pool.k_buffer),qsa_layers=len(kv.qsa_compressed_k_buffer_pool),gdn_layers=len(params.req_to_token_pool.mamba_map),ple_included=True,ple_components=len(ple),ple_bytes_per_state=sum(t[0].nbytes for t in ple),qsa_fp8_shadow_layers=len(kv.qsa_compressed_fp8_k_buffer_pool),added_model_performance_overlays=False)
    def reset(self):
        super().reset()
        if Path('/control/seal-native-ssd').exists():self.storage.store.seal_disk()
    def load_layer_wise(self,counter_index,request_transfers):
        start=time.monotonic_ns()
        if self.raw_tier=='ssd':
            # Pinned SDK session_start returns -702 for disk-only objects and
            # its range GET then returns -600. Keep the image's own complete
            # object GET implementation (MooncakeStore.batch_get_v2), which
            # supports disk replicas and scatters into these native buffers.
            # This is a fixed compatibility path, never a runtime fallback to
            # the retired optimized RAW pipeline. No custom copy kernel or
            # batching/scheduling performance overlay is introduced.
            try:
                # Preserve the vendor linker's original batching across the
                # request_transfers handed to this method; do not serialize
                # requests or substitute our optimized RAW read pipeline.
                by_pool={}
                for rid,transfers in request_transfers:
                    for transfer in transfers:by_pool.setdefault(transfer.name,[]).append(transfer)
                merged=[replace(ts[0],keys=[k for t in ts for k in t.keys],host_indices=torch.cat([t.host_indices for t in ts])) for ts in by_pool.values()]
                results=self.storage.batch_get_v2(merged)
                if not results or not all(all(v) for v in results.values()):raise RuntimeError(('Native disk GET failed',results))
                for layer in range(self.num_layers):self.layer_done_counter.complete(counter_index,layer)
                result=True
            except BaseException as error:
                self.layer_done_counter.fail(counter_index,error)
                vendor.logger.exception('RAW native disk compatibility GET failed')
                result=False
        else:result=super().load_layer_wise(counter_index,request_transfers)
        self.raw_event('raw_vendor_restore',start_ns=start,end_ns=time.monotonic_ns(),requests=len(request_transfers),success=result)
        return result
