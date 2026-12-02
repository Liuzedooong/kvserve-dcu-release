"""Qwen3.8 corrected local NVMe SSD and single-budget HBM LRU, with async restoration."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
from dataclasses import asdict
from profile_factory import create_codecs,backend_stats
from direct_int4_restore import DirectInt4Restore
from index_plan import prepare_batch_indices
from hbm_pool import UnifiedHBMPool
from ssd_io import SSDIO
import json
import logging
import os
import time

import torch

from codec import ObjectCodec
from safe_leases import RequestLeases
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import LayerWiseLoadCounter
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker

logger=logging.getLogger(__name__)
BUDGET=12<<30
RESERVE=64<<20


class Qwen38Linker(UnifiedCacheLinker):
    def __init__(self, server_args, params, *, components):
        if (server_args.tp_size not in (2,4,8) or server_args.dp_size!=1 or params.pp_size!=1
                or params.attn_cp_size!=1 or params.page_size!=64 or len(components)!=2):
            raise ValueError("Qwen3.8 benefit test requires TP2/TP4/TP8 and FULL+MAMBA 64-token pages")
        self.rank=torch.distributed.get_rank()
        self.arm=os.environ["KVSERVE_BENEFIT_ARM"]
        self.scene=os.environ["KVSERVE_BENEFIT_SCENE"]
        kv=params.token_to_kv_pool_allocator.get_kvcache()
        full=kv.full_kv_pool
        reqpool=params.req_to_token_pool
        mamba=reqpool.mamba_pool
        self.device=full.k_buffer[0].device
        torch.cuda.set_device(self.device)
        self.event_lock=threading.RLock()
        self.events=open(f"/tmp/qwen38-benefit-rank{self.rank}.jsonl","a",buffering=1)
        fp8_lc=self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67'
        full_dtype=torch.uint8 if fp8_lc else torch.bfloat16
        full_buffers=[t for pair in zip(full.k_buffer,full.v_buffer) for t in pair]
        expected=(full.k_buffer[0].shape[0],1,64,256)
        if (len(full_buffers)!=24 or tuple(full.k_buffer[0].shape)!=expected
                or tuple(full.v_buffer[0].shape[1:])!=(1,256,64)
                or (fp8_lc and full.dtype!=torch.float8_e5m2)
                or any(t.dtype!=full_dtype for t in full_buffers)):
            raise ValueError(f"Unsupported FULL KV shape {full.k_buffer[0].shape}")
        qsa=[t.view(full.k_buffer[0].shape[0],-1) for t in kv.qsa_compressed_k_buffer_pool]
        states=[mamba.mamba_cache.temporal[i] for i in range(36)]
        conv=[t[i] for t in mamba.mamba_cache.conv for i in range(36)]
        self.full_entry=DevicePoolEntry(name=PoolName.KV,indices_from_pool=PoolName.KV,
            device_pool=full,components=[full.k_buffer,full.v_buffer],
            layer_mapping=dict(kv.full_attention_layer_id_mapping),page_size=64,rows_are_pages=True)
        if self.scene not in ('ssd','hbm') or self.arm not in ('raw','int4','int8','mixhq','composed'):
            raise ValueError('Unknown SSD/HBM fixed profile')
        quant=self.arm!='raw'
        self.stream=torch.cuda.Stream(device=self.device)
        before=torch.cuda.memory_allocated(self.device)
        groups={'kv':[(full_dtype,full_buffers,quant),(torch.bfloat16,qsa,False)],
                'state':[(torch.float32,states,quant),(torch.bfloat16,conv,quant)]}
        self.profile,self.codecs=create_codecs(groups,self.stream,self.arm,rank=self.rank,tp_size=server_args.tp_size)
        self.wire={name:torch.empty((getattr(c,'wire_rows',8 if name=='kv' else 1),c.payload_bytes),
                   dtype=torch.uint8,device=self.device) for name,c in self.codecs.items()}
        for name,c in self.codecs.items():
            if hasattr(c,'bind'):c.bind(self.wire[name])
        self.aggregate_loads=os.environ.get('KVSERVE_AGGREGATE_LOADS')=='1'
        self.index_workspaces={}
        if self.aggregate_loads:
            request_cap=max(16,server_args.max_running_requests or 16)
            context=server_args.context_length
            if not context or context<=0:raise ValueError('Finite context required for index workspace')
            self.index_workspaces={'full':torch.empty(request_cap*context,dtype=torch.int64,device=self.device),
                'state':torch.empty(8192,dtype=torch.int64,device=self.device)}
        self.direct={}
        if os.environ.get('KVSERVE_DIRECT_INT4')=='1' and self.arm!='raw':
            self.direct={name:DirectInt4Restore(c.inner,self.stream,name) for name,c in self.codecs.items() if name=='state' or self.arm=='int4'}
        self._round_trip_check(full_buffers,qsa,states,conv)
        torch.cuda.synchronize(self.device)
        unique={t.untyped_storage().data_ptr():t.untyped_storage().nbytes()
                for t in full_buffers+qsa+states+conv}
        self.active_bytes=sum(unique.values())
        self.codec_lock=threading.RLock()
        self.leases=RequestLeases()
        self.hbm=self.ssd=self.store=None
        self.host={}
        if self.scene=='hbm':
            workspace=torch.cuda.memory_allocated(self.device)-before
            usable=(BUDGET-self.active_bytes-workspace-RESERVE-(1<<20))//4096*4096
            if self.active_bytes>6<<30 or usable<=0:raise ValueError('Invalid active HBM allocation')
            cap=int(os.environ.get('KVSERVE_RESIDENT_CAP_BYTES',str(usable)))
            usable=min(usable,cap)//4096*4096
            self.hbm=UnifiedHBMPool(usable,self.device)
            self.leases=self.hbm.leases
        else:
            sizes={k:c.payload_bytes for k,c in self.codecs.items()}
            self.ssd=SSDIO(os.environ['KVSERVE_LOCAL_SSD'],self.rank,sizes,self.leases,self._event)
            self.host={k:torch.empty_like(w,device='cpu',pin_memory=True) for k,w in self.wire.items()}
        self.pending={}
        self.inflight={}
        self.completed_loads=deque()
        self.completed_offloads=deque()
        self.layer_done_counter=LayerWiseLoadCounter(48)
        reqpool.register_layer_transfer_counter(self.layer_done_counter)
        self.failed=False
        self._active_future=None
        self.audit_verify=os.environ.get('KVSERVE_AUDIT_VERIFY_KV')=='1'
        self.audit_counts={'kv':0,'state':0}
        self.load_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='q38-async-restore')
        torch.cuda.synchronize(self.device)
        extra=torch.cuda.memory_allocated(self.device)-before
        charged=self.active_bytes+extra+RESERVE
        if charged>BUDGET:raise ValueError(f'KV budget exceeded: {charged}/{BUDGET}')
        self._event('bound',scene=self.scene,arm=self.arm,active_bytes=self.active_bytes,
            allocated_extra=extra,charged_bytes=charged,budget=BUDGET,
            arena_bytes=self.hbm.buffer.nbytes if self.hbm else 0,metadata_reserve_bytes=RESERVE,
            object_bytes={k:c.payload_bytes for k,c in self.codecs.items()},
            raw_object_bytes={k:c.raw_bytes for k,c in self.codecs.items()},
            active_main_pages=full.k_buffer[0].shape[0],active_states=states[0].shape[0],
            profile=asdict(self.profile),codec_backends=backend_stats(self.codecs),
            codec_check=True,no_l2=True,eviction_policy='LRU',put_reject_policy=False,
            direct_int4=bool(self.direct),direct_components=list(self.direct),aggregate_loads=self.aggregate_loads,
            index_workspace_bytes=sum(t.nbytes for t in self.index_workspaces.values()),
            async_load=True,bf16_int4_backend='upstream_fixed_hip_and_native_c' if self.arm=='int4' else self.codecs['kv'].backend,
            fp32_gdn_backend='generic_triton',source_commit='a5a42c367937cffc3838aa4a8e22e6dafc1abc69')

    def _event(self,kind,**fields):
        with self.event_lock:
            self.events.write(json.dumps(dict(event=kind,rank=self.rank,monotonic_ns=time.monotonic_ns(),
                thread_id=threading.get_native_id(),**fields))+'\n')

    def _round_trip_check(self,full,qsa,states,conv):
        for name,tensors in (("kv",full+qsa),("state",states+conv)):
            for i,t in enumerate(tensors):
                t[1].fill_(0x38+i%7 if t.dtype==torch.uint8 else (i%7+1)/8)
                t[2].zero_()
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            lc_reference=None
            if name=='kv' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67' and self.arm=='composed':
                from fp8_headmix_reference117 import reference
                with torch.cuda.stream(self.stream):lc_reference=reference(self.codecs[name].inner,[1])[0]
            self.codecs[name].encode(self.wire[name],[1])
            if name in self.direct:self.direct[name].restore(self.wire[name],[(0,2)])
            else:self.codecs[name].decode(self.wire[name],[(0,2)])
            self.stream.synchronize()
            for ti,t in enumerate(tensors):
                if lc_reference is not None and ti<24:
                    expected=lc_reference[ti%2][ti//2,0]
                    actual=t[2,0] if ti%2==0 else t[2,0].transpose(-1,-2)
                    ok=torch.equal(actual.view(torch.uint8),expected.view(torch.uint8))
                else:
                    ok=torch.allclose(t[1],t[2],atol=.01,rtol=.05) if self.arm in ('mixhq','composed') and name=='kv' else torch.equal(t[1],t[2])
                if not ok:
                    raise RuntimeError(f"Qwen3.8 {name} codec startup check failed")
                t[1:3].zero_()
        torch.cuda.current_stream(self.device).synchronize()

    def _key(self,name,key):
        return f"{self.profile.wire_format}-r{self.rank}-{name}-{key}"

    def _exists(self,name,keys):
        if self.failed:return [False]*len(keys)
        typed=[self._key(name,k) for k in keys]
        if self.hbm:return [k in self.hbm.entries for k in typed]
        return [x==1 for x in self.ssd.exists(name,typed)]

    def _transfers(self, transfers):
        mapping={t.name:t for t in transfers}
        kv=mapping.get(PoolName.KV)
        state=mapping.get(PoolName.MAMBA)
        if kv is not None and not kv.keys: kv=None
        if state is not None and not state.keys: state=None
        if kv is None and state is None:
            raise ValueError("No hybrid cache objects in transfer")
        return kv,state

    def lookup(self,rid,transfers):
        kv,state=self._transfers(transfers)
        if kv is None:return []
        found=self._exists("kv",kv.keys)
        checkpoints=self._exists("state",kv.keys)
        count=0
        for ok in found:
            if not ok: break
            count+=1
        return [n for n in range(1,count+1) if checkpoints[n-1]]

    def revalidate_load(self,transfers):
        kv,state=self._transfers(transfers)
        return (kv is None or all(self._exists("kv",kv.keys))) and (state is None or all(self._exists("state",state.keys)))

    def load(self,rid,transfers):
        if rid in self.pending or rid in self.inflight or not self.revalidate_load(transfers):
            return False
        kv,state=self._transfers(transfers)
        keys=([self._key("kv",key) for key in kv.keys] if kv else [])+([self._key("state",key) for key in state.keys] if state else [])
        if self.store:
            statuses=list(self.store.batch_get_session_start(keys))
            if len(statuses)!=len(keys) or any(x!=0 for x in statuses):
                valid=[key for key,status in zip(keys,statuses) if status==0]
                if valid: self.store.batch_get_session_end(valid)
                return False
        self.leases.replace(rid,keys)
        self.pending[rid]=(transfers,keys)
        return True

    def abort_prepared_load(self,rid):
        if rid in self.inflight:
            self._active_future.result()
            self._event("abort_inflight_fenced",rid=rid)
        if rid not in self.pending:
            self.leases.release(rid)

    def cancel_queued_load(self,rid):
        if rid in self.inflight:
            self._active_future.result()
            self._event("cancel_inflight_fenced",rid=rid)
            return True
        queued=self.pending.pop(rid,None)
        if queued and self.store:
            self.store.batch_get_session_end(queued[1])
        self.leases.release(rid)
        return queued is not None

    def _put(self,name,keys,rows):
        c=self.codecs[name]
        pending=[(k,r) for k,r,exists in zip(keys,rows,self._exists(name,keys)) if not exists]
        saved=0
        for start in range(0,len(pending),8 if name=='kv' else 1):
            batch=pending[start:start+(8 if name=='kv' else 1)]
            with self.codec_lock:
                c.encode(self.wire[name],[r for _,r in batch])
                if self.hbm:
                    targets=[(self._key(name,k),self.hbm.allocate(self._key(name,k),c.payload_bytes)) for k,_ in batch]
                    with torch.cuda.stream(self.stream):
                        for i,(key,(offset,extent)) in enumerate(targets):
                            self.hbm.buffer[offset:offset+c.payload_bytes].copy_(self.wire[name][i])
                    self.stream.synchronize()
                    for key,(offset,extent) in targets:self.hbm.entries[key]=(offset,extent,c.payload_bytes)
                    saved+=len(targets)
                else:
                    with torch.cuda.stream(self.stream):
                        self.host[name][:len(batch)].copy_(self.wire[name][:len(batch)],non_blocking=True)
                    self.stream.synchronize()
                    saved+=self.ssd.put(name,[self._key(name,k) for k,_ in batch],self.host[name])
        return saved,0

    def offload(self,transfers):
        if self.failed:
            return False
        kv,state=self._transfers(transfers)
        rows=self.full_entry.prepare_locations(kv.device_indices) if kv else []
        state_rows=state.device_indices.tolist() if state else []
        if state and len(state_rows)!=len(state.keys):
            raise ValueError("State OFFLOAD indices must be one per checkpoint")
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        start=time.perf_counter()
        before=self.hbm.evictions if self.hbm else 0
        try:
            pages,refused=self._put("kv",kv.keys,rows) if kv else (0,0)
            checkpoints,state_refused=self._put("state",state.keys,state_rows) if state else (0,0)
            success=refused+state_refused==0
            if pages or checkpoints or not success:
                self._event("put",pages=pages,states=checkpoints,refused=refused+state_refused,
                    evicted=(self.hbm.evictions-before) if self.hbm else 0,
                    elapsed_ms=(time.perf_counter()-start)*1000,
                    codec_backends=backend_stats(self.codecs),native_encode_calls={k:getattr(getattr(c,"native",None),"calls",0) for k,c in self.codecs.items()}, resident_objects=len(self.hbm.entries) if self.hbm else None,
                    resident_bytes=sum(v[1] for v in self.hbm.entries.values()) if self.hbm else None)
        except Exception as error:
            self.failed=True
            success=False
            self._event("put_failed",error=str(error))
            logger.exception("Qwen3.8 cache backup failed")
        self.completed_offloads.append(success)
        return True

    def _get(self,name,keys,targets):
        if len(keys)!=len(targets):raise ValueError('Restore key/target groups disagree')
        c=self.codecs[name]
        direct=getattr(self,'direct',{}).get(name)
        if direct is not None and self.hbm:
            start=time.monotonic_ns();entries=[]
            for key,rows in zip(keys,targets):
                typed=self._key(name,key)
                offset,_,size=self.hbm.entries[typed]
                assert size==c.payload_bytes
                entries.extend((int(offset),int(row)) for row in rows)
                self.hbm.touch(typed)
            direct.restore(self.hbm.buffer,entries)
            self.stream.synchronize()
            if getattr(self,'audit_verify',False) and self.audit_counts[name]<2 and entries:
                offset,row=entries[0]
                with torch.cuda.stream(self.stream):self.wire[name][0].copy_(self.hbm.buffer[offset:offset+c.payload_bytes])
                self.stream.synchronize()
                from audit_reference import verify_model_profile
                proof=verify_model_profile(c,self.wire[name],[(0,row)],name)
                self.audit_counts[name]+=1
                self._event('audit_model_kv_reference',object_kind=name,**proof)
            self._event('restore_batch',object_kind=name,objects=len(keys),buffer=0,
                start_ns=start,end_ns=time.monotonic_ns(),ssd=False,direct_resident=True)
            return len(keys)
        width=8 if name=='kv' else 1
        chunks=[(keys[i:i+width],targets[i:i+width]) for i in range(0,len(keys),width)]
        future=None
        if self.ssd and chunks:
            future=self.ssd.submit(name,[self._key(name,k) for k in chunks[0][0]],0)
        next_future=None
        pipeline=bool(direct is not None and self.ssd)
        releases=[torch.cuda.Event(),torch.cuda.Event()] if pipeline else []
        release_valid=[False,False]
        group_started=time.monotonic_ns()
        try:
            for i,(subset,destinations) in enumerate(chunks):
                typed=[self._key(name,k) for k in subset]
                next_future=None
                if self.ssd:
                    if i+1<len(chunks):
                        buf=(i+1)%2
                        if pipeline and release_valid[buf]:releases[buf].synchronize()
                        next_future=self.ssd.submit(name,[self._key(name,k) for k in chunks[i+1][0]],(i+1)%2)
                    host=future.result()
                start=time.monotonic_ns()
                with torch.cuda.stream(self.stream):
                    if self.ssd:
                        self.wire[name][:len(subset)].copy_(host,non_blocking=True)
                        if pipeline:
                            releases[i%2].record(self.stream);release_valid[i%2]=True
                    else:
                        for j,key in enumerate(typed):
                            offset,_,size=self.hbm.entries[key]
                            assert size==c.payload_bytes
                            self.wire[name][j].copy_(self.hbm.buffer[offset:offset+size])
                            self.hbm.touch(key)
                entries=[(slot,row) for slot,rows in enumerate(destinations) for row in rows]
                if direct is not None:
                    direct.restore(self.wire[name],[(slot*c.payload_bytes,row) for slot,row in entries])
                else:c.decode(self.wire[name],entries)
                audited=getattr(self,'audit_verify',False) and self.audit_counts[name]<2
                if not pipeline or audited:self.stream.synchronize()
                if audited:
                    from audit_reference import verify_model_profile
                    proof=verify_model_profile(c,self.wire[name],entries,name)
                    self.audit_counts[name]+=1
                    self._event('audit_model_kv_reference',object_kind=name,**proof)
                self._event('restore_enqueue' if pipeline and not audited else 'restore_batch',object_kind=name,objects=len(subset),buffer=i%2,
                    start_ns=start,end_ns=time.monotonic_ns(),ssd=self.ssd is not None)
                future=next_future
            if pipeline:
                self.stream.synchronize()
                self._event('restore_group_complete',object_kind=name,objects=len(keys),
                    start_ns=group_started,end_ns=time.monotonic_ns(),ssd=True,pipeline=True)
        except BaseException:
            # Drain prefetched readers before releasing their slots and staging buffers.
            for job in set(f for f in (future,next_future) if f is not None):
                try:job.result()
                except BaseException:pass
            self.stream.synchronize()
            if self.ssd:self._event('prefetch_error_drained',object_kind=name)
            raise
        return len(keys)

    def start_layer_wise_loading(self):
        if not self.pending:return -1
        queued,self.pending=self.pending,{}
        self.inflight=queued
        index=self.layer_done_counter.update_producer()
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self._event('async_load_submit',batch=index,rids=list(queued))
        self._active_future=self.load_worker.submit(self._restore_queued,queued,index)
        return index

    def num_completed_loads(self):return len(self.completed_loads)
    def pop_completed_load(self):return self.completed_loads.popleft()
    def num_completed_offloads(self):return len(self.completed_offloads)
    def pop_completed_offload(self):return self.completed_offloads.popleft()

    def reset(self):
        if self._active_future is not None:self._active_future.result()
        for rid in list(self.pending):self.cancel_queued_load(rid)
        self.stream.synchronize()
        self.leases.clear()
        self.completed_loads.clear()
        self.completed_offloads.clear()
        self.layer_done_counter.reset()
        # /flush_cache clears model pools while independent RAM/GPU history remains available.
        self._event("reset",outstanding_leases=len(self.leases.requests))

    def close(self):
        self.reset()
        self.load_worker.shutdown(wait=True)
        if self.ssd:self.ssd.close()
        for c in self.codecs.values():
            if hasattr(c,'close'):c.close()
        self.events.close()

    def _restore_queued(self,queued,index):
        torch.cuda.set_device(self.device)
        start=time.monotonic_ns()
        stats={};payloads={};checkpoints={};state_only={}
        success=False
        try:
            with self.codec_lock:
                combined={'kv':([],[]),'state':([],[])}
                aggregate=getattr(self,'aggregate_loads',False)
                items=[(rid,*self._transfers(transfers)) for rid,(transfers,_) in queued.items()]
                plan=None
                if aggregate:
                    with torch.cuda.stream(self.stream):
                        plan=prepare_batch_indices(items,self.full_entry,getattr(self,'index_workspaces',None))
                if plan is not None:
                    self._event('batch_index_plan',batch=index,requests=len(items),
                        full_queries=plan.full_queries,state_queries=plan.state_queries)
                for rid,kv,state in items:
                    if kv:
                        rows=plan.full[rid] if plan is not None else self.full_entry.prepare_locations(kv.device_indices)
                        if aggregate:
                            combined['kv'][0].extend(kv.keys);combined['kv'][1].extend([[r] for r in rows])
                        else:self._get('kv',kv.keys,[[r] for r in rows])
                    if state:
                        if aggregate:
                            if len(state.keys)!=1:raise ValueError('Expected one recurrent checkpoint per request')
                            combined['state'][0].extend(state.keys);combined['state'][1].append(plan.state[rid])
                        else:self._get('state',state.keys,[state.device_indices.tolist()])
                    stats[rid]=len(kv.keys)*64 if kv else 0
                    checkpoints[rid]=len(state.keys) if state else 0
                    payloads[rid]=(len(kv.keys)*self.codecs['kv'].payload_bytes if kv else 0)+(len(state.keys)*self.codecs['state'].payload_bytes if state else 0)
                    if not kv and state:state_only[rid]=getattr(state,'_kvserve_prefix_tokens',0)
                if aggregate:
                    for name,(keys,targets) in combined.items():
                        if keys:self._get(name,keys,targets)
            success=True
            self._event('get',requests=stats,checkpoints=checkpoints,payload_bytes=payloads,
                state_only_prefix=state_only,elapsed_ms=(time.monotonic_ns()-start)/1e6,async_batch=index)
        except Exception as error:
            # Also fence failures in batch-index preparation, before _get runs.
            if hasattr(self,'stream'):
                try:self.stream.synchronize()
                except Exception as fence_error:
                    self._event('restore_failure_fence_error',error=str(fence_error))
            self.failed=True
            self._event('get_failed',error=str(error),rids=list(queued))
            self.layer_done_counter.fail(index,error)
            logger.exception('Corrected hybrid restoration failed')
        finally:
            for rid in queued:self.leases.release(rid)
            self.inflight={}
            self.completed_loads.append((list(queued),success))
            if success:
                for layer in range(48):self.layer_done_counter.complete(index,layer)

