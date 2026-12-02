"""Qwen3.8 old-SGLang adapter: separate codec directions, bounded storage pipelines."""
from qwen38_linker_base import *
from qwen38_linker_base import Qwen38Linker as PreviousLinker
from async_events import AsyncEvents,bind_io_thread
from ssd_pipeline import SSDIO
from hbm_arena import UnifiedHBMPool
from hybrid_encode import HybridArenaEncoder
from device_counter import DeviceEventCounter
from contextlib import ExitStack
from types import SimpleNamespace
from stage_timing import StageTiming
from composed_arena import ComposedArena
from startup_warmup import warm_runtime


class Qwen38Linker(PreviousLinker):
    def __init__(self,server_args,params,*,components):
        if (server_args.tp_size not in (2,4,8) or server_args.dp_size!=1 or params.pp_size!=1
                or params.attn_cp_size!=1 or params.page_size!=64 or len(components)!=2):
            raise ValueError('Requires TP2/TP4/TP8 FULL+GDN with 64-token pages')
        self.rank=torch.distributed.get_rank();self.arm=os.environ['KVSERVE_BENEFIT_ARM'];self.scene=os.environ['KVSERVE_BENEFIT_SCENE']
        if self.scene not in ('ssd','hbm') or self.arm not in ('raw','int4','int8','mixhq','composed'):raise ValueError('Unknown fixed profile')
        kv=params.token_to_kv_pool_allocator.get_kvcache();full=kv.full_kv_pool;reqpool=params.req_to_token_pool;mamba=reqpool.mamba_pool
        self.device=full.k_buffer[0].device;torch.cuda.set_device(self.device)
        fp8_lc=self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67'
        full_dtype=torch.uint8 if fp8_lc else torch.bfloat16
        full_buffers=[t for pair in zip(full.k_buffer,full.v_buffer) for t in pair]
        if (len(full_buffers)!=24 or tuple(full.k_buffer[0].shape[1:])!=(1,64,256)
                or tuple(full.v_buffer[0].shape[1:])!=(1,256,64)
                or (fp8_lc and full.dtype!=torch.float8_e5m2)
                or any(t.dtype!=full_dtype for t in full_buffers)):raise ValueError('Unsupported FULL geometry')
        qsa=[t.view(full.k_buffer[0].shape[0],-1) for t in kv.qsa_compressed_k_buffer_pool]
        states=[mamba.mamba_cache.temporal[i] for i in range(36)]
        conv=[t[i] for t in mamba.mamba_cache.conv for i in range(36)]
        self.full_entry=DevicePoolEntry(name=PoolName.KV,indices_from_pool=PoolName.KV,device_pool=full,
            components=[full.k_buffer,full.v_buffer],layer_mapping=dict(kv.full_attention_layer_id_mapping),page_size=64,rows_are_pages=True)
        self.event_writer=AsyncEvents(f'/tmp/qwen38-benefit-rank{self.rank}.jsonl',self.rank)
        self.timings=StageTiming(os.environ.get('KVSERVE_PROFILE_STAGES','0')=='1',self._event)
        self.encode_stream=torch.cuda.Stream(device=self.device);self.stream=self.encode_stream
        before=torch.cuda.memory_allocated(self.device);quant=self.arm!='raw'
        from qsa_safe_scatter import SafeQSAScatter
        self.qsa_scatter=SafeQSAScatter(kv,self._event) if self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67' and (os.environ.get('KVSERVE_HBM_RUNTIME_CONFIG')=='1' or os.environ.get('KVSERVE_QSA_SAFE_SCATTER')=='1') else None
        groups={'kv':[(full_dtype,full_buffers,quant),(torch.bfloat16,qsa,False)],
                'state':[(torch.float32,states,quant),(torch.bfloat16,conv,quant)]}
        self.profile,self.codecs=create_codecs(groups,self.encode_stream,self.arm,rank=self.rank,tp_size=server_args.tp_size)
        self.widths={'kv':8,'state':1 if self.arm=='raw' else 4};self.put_widths={'kv':32,'state':4}
        def wires(codecs):
            result={n:torch.empty((getattr(c,'wire_rows',8),c.payload_bytes),dtype=torch.uint8,device=self.device) for n,c in codecs.items()}
            for n,c in codecs.items():c.bind(result[n])
            return result
        self.wire=wires(self.codecs);self.direct={}
        self._round_trip_check(full_buffers,qsa,states,conv)
        self.stream=torch.cuda.Stream(device=self.device)
        self.copy_stream=torch.cuda.Stream(device=self.device);self.save_copy_stream=torch.cuda.Stream(device=self.device)
        _,self.restore_codecs=create_codecs(groups,self.stream,self.arm,rank=self.rank,tp_size=server_args.tp_size)
        self.restore_wire=wires(self.restore_codecs)
        # Two device receive buffers per kind. The second isn't rebound to a native plan;
        # direct decoders consume it by registered offset. Generic fallback stays on slot 0.
        self.receive_depth=int(os.environ.get('KVSERVE_SSD_DEPTH','2'))
        if not 2<=self.receive_depth<=4:raise ValueError('Receive depth must be 2..4')
        self.receive={n:[self.restore_wire[n]]+[torch.empty_like(self.restore_wire[n]) for _ in range(self.receive_depth-1)] for n in self.codecs}
        self.aggregate_loads=True
        context=server_args.context_length;request_cap=max(16,server_args.max_running_requests or 16)
        if not context or context<=0:raise ValueError('Finite context required for charged indices')
        self.index_workspaces={'full':torch.empty(request_cap*context,dtype=torch.int64,device=self.device),
                               'state':torch.empty(8192,dtype=torch.int64,device=self.device)}
        compact_count=1+request_cap*context//64+8192
        self.index_workspaces['rows_gpu']=torch.empty(compact_count,dtype=torch.int64,device=self.device)
        self.index_workspaces['rows_host']=torch.empty(compact_count,dtype=torch.int64,pin_memory=True)
        self.direct={};self.arena_encoders={}
        if quant:
            for name in ('kv','state'):
                if name=='state' and getattr(self.restore_codecs[name].inner,'backend','')=='selected153_gdn130_INT4_native':
                    self.direct[name]=self.restore_codecs[name].inner
                    continue
                if name=='state' or self.arm=='int4':
                    self.direct[name]=DirectInt4Restore(self.restore_codecs[name].inner,self.stream,name)
                    self.arena_encoders[name]=HybridArenaEncoder(self.codecs[name].inner,self.encode_stream,name)
        if self.arm in ('mixhq','composed') and self.codecs['kv'].inner.fused is not None:
            self.direct['kv']=ComposedArena(self.restore_codecs['kv'].inner,self.stream)
            self.direct['kv'].timings=self.timings
            self.arena_encoders['kv']=ComposedArena(self.codecs['kv'].inner,self.encode_stream)
        full_ids=[k for k,v in sorted(kv.full_attention_layer_id_mapping.items(),key=lambda item:item[1])]
        state_ids=[k for k,v in sorted(reqpool.mamba_map.items(),key=lambda item:item[1])]
        self.layerwise=all(n in self.direct for n in ('kv','state')) and self.scene=='hbm' and os.environ.get('KVSERVE_LAYERWISE','1')=='1'
        if self.layerwise:
            if len(full_ids)!=12 or len(state_ids)!=36 or set(full_ids)|set(state_ids)!=set(range(48)) or set(full_ids)&set(state_ids):raise ValueError('Incomplete physical layer mapping')
            self.direct['kv'].configure_layers(full_ids);self.direct['state'].configure_layers(state_ids)
        self.layer_kind={layer:('kv' if layer in full_ids else 'state') for layer in range(48)}
        if hasattr(self,'_build_followup'):
            self._build_followup(server_args,groups,full_ids,state_ids)
        # Allocate bounded metadata before sizing the resident arena: both the
        # runtime toggle's inactive banks and production's active banks are charged.
        from deferred_offload_indices import DeferredOffloadIndices
        self.deferred_indices=DeferredOffloadIndices(self,context) if self.arm=='composed' and os.environ.get('KVSERVE_COMPOSED_CODEC')=='lc67' and (os.environ.get('KVSERVE_HBM_RUNTIME_CONFIG')=='1' or os.environ.get('KVSERVE_DEFERRED_INDICES')=='1') else None
        # Decoder warmup uses private destinations; the live model buffers stay intact.
        warm_runtime(self.arena_encoders,self.direct,self.restore_wire)
        self.leases=RequestLeases();self.hbm=self.ssd=self.store=None
        self.host={n:[torch.empty((self.put_widths[n],c.payload_bytes),dtype=torch.uint8,pin_memory=True) for _ in range(2)] for n,c in self.codecs.items()} if self.scene=='ssd' else {}
        self.codec_lock=threading.RLock()  # Compatibility only; directions own separate workspaces.
        self.pool_lock=threading.RLock();self.control_lock=threading.RLock()
        torch.cuda.synchronize(self.device)
        unique={t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in full_buffers+qsa+states+conv}
        self.active_bytes=sum(unique.values())
        if self.scene=='hbm':
            workspace=torch.cuda.memory_allocated(self.device)-before
            usable=(BUDGET-self.active_bytes-workspace-RESERVE-(1<<20))//4096*4096
            active_cap=int(float(os.environ.get('KVSERVE_ACTIVE_GIB','6'))*2**30)
            if not 4<<30<=active_cap<=10<<30 or self.active_bytes>active_cap or usable<=0:raise ValueError('Invalid HBM allocation')
            cap=int(os.environ.get('KVSERVE_RESIDENT_CAP_BYTES',str(usable)));usable=min(usable,cap)//4096*4096
            self.hbm=UnifiedHBMPool(usable,self.device);self.leases=self.hbm.leases
        else:self.ssd=SSDIO(os.environ['KVSERVE_LOCAL_SSD'],self.rank,{n:c.payload_bytes for n,c in self.codecs.items()},self.leases,self._event,self.widths,
            pitched=set(self.direct) if os.environ.get('KVSERVE_SSD_PITCHED','0')=='1' else ())
        self.pending={};self.inflight={};self.completed_loads=deque();self.completed_offloads=deque()
        self.layer_done_counter=DeviceEventCounter(48,event=self._event if os.environ.get('KVSERVE_PROFILE_LAYER_WAIT')=='1' else None);reqpool.register_layer_transfer_counter(self.layer_done_counter)
        kv.register_layer_transfer_counter(self.layer_done_counter)
        self.failed=False;self._active_future=None;self._save_futures=deque()
        self.save_slots=threading.BoundedSemaphore(2)
        self.audit_verify=os.environ.get('KVSERVE_AUDIT_VERIFY_KV')=='1';self.audit_counts={'kv':0,'state':0}
        self.load_worker=ThreadPoolExecutor(max_workers=1,initializer=bind_io_thread,thread_name_prefix='kv-restore')
        self.save_worker=ThreadPoolExecutor(max_workers=1,initializer=bind_io_thread,thread_name_prefix='kv-save')
        torch.cuda.synchronize(self.device)
        extra=torch.cuda.memory_allocated(self.device)-before;charged=self.active_bytes+extra+RESERVE
        self.charged_bytes=charged;self.workspace_bytes=extra
        if charged>BUDGET:raise ValueError(f'KV budget exceeded: {charged}/{BUDGET}')
        self._event('bound',scene=self.scene,arm=self.arm,active_bytes=self.active_bytes,allocated_extra=extra,
            charged_bytes=charged,budget=BUDGET,arena_bytes=self.hbm.buffer.nbytes if self.hbm else 0,
            object_bytes={n:c.payload_bytes for n,c in self.codecs.items()},raw_object_bytes={n:c.raw_bytes for n,c in self.codecs.items()},
            profile=asdict(self.profile),codec_backends=backend_stats(self.codecs),async_save=True,separate_codec_directions=True,
            layerwise_events=self.layerwise,direct_components=list(self.direct),no_l2=True,eviction_policy='LRU',put_reject_policy=False,
            index_workspace_bytes=sum(t.nbytes for t in self.index_workspaces.values() if t.is_cuda),metadata_reserve_bytes=RESERVE)

    def _event(self,kind,**fields):self.event_writer(kind,**fields)

    def _fence(self,*streams):
        errors=[]
        for stream in streams:
            try:stream.synchronize()
            except BaseException as error:errors.append(str(error))
        if errors:
            self.failed=True
            logger.error('GPU stream fencing failed; adapter is poisoned: %s',errors)
        return errors

    def _exists(self,name,keys):
        if self.failed:return [False]*len(keys)
        typed=[self._key(name,k) for k in keys]
        if self.hbm:return self.hbm.exists(typed)
        return [x==1 for x in self.ssd.exists(name,typed)]

    def load(self,rid,transfers):
        # Existence check + lease publication must be atomic against eviction.
        with ExitStack() as stack:
            if self.hbm:stack.enter_context(self.hbm.lock)
            else:
                for name in ('kv','state'):stack.enter_context(self.ssd.backends[name].lock)
            return super().load(rid,transfers)

    def lookup(self,rid,transfers):
        if self.failed:return []
        kv,_=self._transfers(transfers)
        if kv is None:return []
        with ExitStack() as stack:
            if self.hbm:
                stack.enter_context(self.hbm.lock);full=self.hbm.entries;state=full
            else:
                for name in ('kv','state'):stack.enter_context(self.ssd.backends[name].lock)
                full=self.ssd.backends['kv'].index;state=self.ssd.backends['state'].index
            result=[]
            for i,key in enumerate(kv.keys):
                if self._key('kv',key) not in full:break
                if self._key('state',key) in state:result.append(i+1)
            return result

    def _put(self,name,keys,rows):
        if len(keys)!=len(rows):raise ValueError('Offload key/source count mismatch')
        c=self.codecs[name];found=self._exists(name,keys);unique={}
        for k,r,exists in zip(keys,rows,found):
            if not exists and k not in unique:unique[k]=r
        pending=list(unique.items());saved=0
        if self.hbm:
            capacity=self.hbm.buffer.numel()//((c.payload_bytes+4095)//4096*4096)
            if not capacity:raise ValueError('A compressed object exceeds the HBM arena')
            width=min(self.put_widths[name],capacity)
            for first in range(0,len(pending),width):
                batch=pending[first:first+width];typed=[self._key(name,k) for k,_ in batch]
                reserved=self.hbm.reserve_many(typed,c.payload_bytes)
                try:
                    encoder=self.arena_encoders.get(name)
                    if encoder is not None:
                        with self.timings.span('encode_direct_resident',self.encode_stream,object_kind=name,objects=len(batch)):
                            encoder.encode(self.hbm.buffer,[(r,reserved[k][0]) for k,(_,r) in zip(typed,batch)])
                    else:
                        for first_slot in range(0,len(batch),self.widths[name]):
                            subset=batch[first_slot:first_slot+self.widths[name]]
                            c.enqueue_encode(self.wire[name],[r for _,r in subset])
                            with torch.cuda.stream(self.encode_stream):
                                for slot,key in enumerate(typed[first_slot:first_slot+len(subset)]):
                                    offset=reserved[key][0];self.hbm.buffer[offset:offset+c.payload_bytes].copy_(self.wire[name][slot])
                    self.encode_stream.synchronize();self.hbm.publish(reserved);saved+=len(batch)
                except BaseException:
                    self._fence(self.encode_stream);self.hbm.rollback(reserved);raise
            return saved,0
        futures=[None,None];copied=[None,None];all_jobs=[]
        try:
            for group_first in range(0,len(pending),self.put_widths[name]):
                group=pending[group_first:group_first+self.put_widths[name]];buffer=(group_first//self.put_widths[name])%2
                if futures[buffer] is not None:saved+=futures[buffer].result();futures[buffer]=None
                host=self.host[name][buffer]
                encode_width=min(self.widths[name],self.wire[name].shape[0])
                for first in range(0,len(group),encode_width):
                    batch=group[first:first+encode_width]
                    if copied[buffer] is not None:self.encode_stream.wait_event(copied[buffer])
                    # One fixed wire: wait for the previous D2H, whichever host slot it used.
                    previous=getattr(self,'_last_save_copy',None)
                    if previous is not None:self.encode_stream.wait_event(previous)
                    with self.timings.span('encode_wire',self.encode_stream,object_kind=name,objects=len(batch)):
                        c.enqueue_encode(self.wire[name],[r for _,r in batch])
                    ready=torch.cuda.Event();ready.record(self.encode_stream)
                    with torch.cuda.stream(self.save_copy_stream):
                        self.save_copy_stream.wait_event(ready)
                        with self.timings.span('D2H',self.save_copy_stream,object_kind=name,objects=len(batch)):
                            host[first:first+len(batch)].copy_(self.wire[name][:len(batch)],non_blocking=True)
                        copied[buffer]=torch.cuda.Event();copied[buffer].record(self.save_copy_stream)
                    self._last_save_copy=copied[buffer]
                copied[buffer].synchronize()
                job=self.ssd.submit_put(name,[self._key(name,k) for k,_ in group],host[:len(group)])
                futures[buffer]=job;all_jobs.append(job)
            for job in futures:
                if job is not None:saved+=job.result()
            return saved,0
        except BaseException:
            self._fence(self.save_copy_stream,self.encode_stream)
            for job in all_jobs:
                try:job.result()
                except BaseException:pass
            raise

    def offload(self,transfers):
        if self.failed:return False
        kv,state=self._transfers(transfers)
        # Snapshot only dynamic row IDs; tree locks keep source storage alive until ack.
        rows=self.full_entry.prepare_locations(kv.device_indices) if kv else []
        state_rows=state.device_indices.tolist() if state else []
        if state and len(state_rows)!=len(state.keys):raise ValueError('State offload count mismatch')
        kv=SimpleNamespace(keys=tuple(kv.keys)) if kv else None
        state=SimpleNamespace(keys=tuple(state.keys)) if state else None
        ready=torch.cuda.Event();ready.record(torch.cuda.current_stream(self.device))
        self.save_slots.acquire()
        ownership={'reported':False}
        try:
            job=self.save_worker.submit(self._save,kv,state,rows,state_rows,ready,ownership)
        except BaseException:self.save_slots.release();raise
        def settled(future):
            if future.exception() is not None and not ownership['reported']:
                self.failed=True;ownership['reported']=True
                self.completed_offloads.append(False);self.save_slots.release()
                logger.error('Save worker failed before reporting completion: %s',future.exception())
        job.add_done_callback(settled)
        self._save_futures.append(job)
        while self._save_futures and self._save_futures[0].done():self._save_futures.popleft()
        return True

    def _save(self,kv,state,rows,state_rows,ready,ownership):
        success=False;started=time.monotonic_ns()
        try:
            torch.cuda.set_device(self.device)
            if self.failed:raise RuntimeError('Adapter has been poisoned by an earlier failure')
            self.encode_stream.wait_event(ready)
            evictions_before=self.hbm.evictions if self.hbm else 0
            pages,_=self._put('kv',list(kv.keys),rows) if kv else (0,0)
            checkpoints,_=self._put('state',list(state.keys),state_rows) if state else (0,0)
            success=True
            self._event('put',pages=pages,states=checkpoints,refused=0,
                        evicted=(self.hbm.evictions-evictions_before) if self.hbm else 0,
                        evictions_total=self.hbm.evictions if self.hbm else 0,
                        resident_bytes=(self.hbm.buffer.numel()-self.hbm.total_free) if self.hbm else 0,elapsed_ms=(time.monotonic_ns()-started)/1e6)
        except BaseException as error:
            self.failed=True;self._fence(self.encode_stream,self.save_copy_stream)
            self._event('put_failed',error=str(error));logger.exception('Asynchronous cache save failed')
        finally:
            self.timings.finish()
            ownership['reported']=True;self.completed_offloads.append(success);self.save_slots.release()

    def start_layer_wise_loading(self):
        with self.control_lock:
            if not self.pending:return -1
            # The old interface has one active ownership map. Retire its worker before
            # publishing a new map; GPU layer events still overlap with model forward.
            if self._active_future is not None:self._active_future.result()
            return super().start_layer_wise_loading()

    def _get(self,name,keys,targets):
        return self._restore_groups([(name,keys,targets)])

    def _restore_groups(self,groups):
        if self.hbm:
            for name,keys,targets in groups:
                if len(keys)!=len(targets):raise ValueError('Restore key/target mismatch')
                c=self.restore_codecs[name];typed=[self._key(name,k) for k in keys]
                entries=self.hbm.snapshot(typed);direct=self.direct.get(name)
                if direct is not None:
                    pairs=[(off,row) for (off,_,size),rows in zip(entries,targets) for row in rows]
                    if any(size!=c.payload_bytes for _,_,size in entries):raise ValueError('HBM packet geometry')
                    with self.timings.span('restore_resident',self.stream,object_kind=name,objects=len(keys)):
                        direct.restore(self.hbm.buffer,pairs)
                else:
                    for first in range(0,len(keys),self.widths[name]):
                        batch=entries[first:first+self.widths[name]];wire=self.restore_wire[name]
                        with torch.cuda.stream(self.stream):
                            for slot,(off,_,size) in enumerate(batch):wire[slot,:size].copy_(self.hbm.buffer[off:off+size])
                        c.decode(wire,[(slot,row) for slot,rows in enumerate(targets[first:first+len(batch)]) for row in rows])
            return
        # Interleave FULL and GDN jobs; both start I/O before either component finishes.
        chunks=[];parts=[]
        for name,keys,targets in groups:
            if len(keys)!=len(targets):raise ValueError('Restore key/target mismatch')
            width=self.widths[name]
            parts.append([(name,keys[i:i+width],targets[i:i+width]) for i in range(0,len(keys),width)])
        for i in range(max((len(p) for p in parts),default=0)):
            chunks.extend(p[i] for p in parts if i<len(p))
        jobs={};counts={n:0 for n in self.codecs};states={};inflight=[]
        def submit(index):
            name,keys,_=chunks[index];buffer=counts[name]%self.ssd.depth;counts[name]+=1
            state=states.get((name,buffer))
            if state is not None:state['host_free'].synchronize()
            job=self.ssd.submit(name,[self._key(name,k) for k in keys],buffer)
            jobs[index]=(job,buffer);inflight.append(job)
        # Only one outstanding reader per (kind, slot); bounded to two jobs initially.
        try:
            for i in range(min(self.receive_depth,len(chunks))):submit(i)
            for i,(name,keys,targets) in enumerate(chunks):
                job,buffer=jobs.pop(i);host=job.result();direct=self.direct.get(name);c=self.restore_codecs[name]
                # Generic codecs have immutable wire binding; their device reuse is serialized.
                wire=self.receive[name][buffer] if direct is not None else self.restore_wire[name]
                previous=states.get((name,buffer))
                if previous is not None:self.copy_stream.wait_event(previous['decoded'])
                pairs=[(slot,row) for slot,rows in enumerate(targets) for row in rows]
                if isinstance(direct,ComposedArena):
                    copied,done=direct.restore_host(wire,host,pairs,self.copy_stream)
                    states[(name,buffer)]={'host_free':copied,'decoded':done}
                    next_index=i+self.receive_depth
                    if next_index<len(chunks):submit(next_index)
                    continue
                if direct is None and hasattr(c.inner,'validate_host'):
                    copied,done=c.decode_host(wire,host,pairs,self.copy_stream)
                    states[(name,buffer)]={'host_free':copied,'decoded':done}
                    next_index=i+self.receive_depth
                    if next_index<len(chunks):submit(next_index)
                    continue
                if direct is None:self.copy_stream.wait_stream(self.stream)
                with torch.cuda.stream(self.copy_stream):
                    with self.timings.span('H2D',self.copy_stream,object_kind=name,objects=len(keys)):
                        if direct is not None:
                            from pitched_copy import copy_packet_ranges
                            copied=copy_packet_ranges(wire,host,self.copy_stream)
                        else:
                            wire[:len(keys)].copy_(host,non_blocking=True)
                            copied=torch.cuda.Event();copied.record(self.copy_stream)
                self.stream.wait_event(copied)
                with self.timings.span('restore_staging',self.stream,object_kind=name,objects=len(keys)):
                    if direct is not None:direct.restore(wire,[(slot*c.payload_bytes,row) for slot,row in pairs])
                    else:c.decode(wire,pairs)
                done=torch.cuda.Event();done.record(self.stream)
                states[(name,buffer)]={'host_free':copied,'decoded':done}
                self._event('restore_enqueue',object_kind=name,objects=len(keys),ssd=True,buffer=buffer)
                next_index=i+self.receive_depth
                if next_index<len(chunks):submit(next_index)
        except BaseException:
            for job in inflight:
                try:job.result()
                except BaseException:pass
            self._fence(self.copy_stream,self.stream);raise

    def _restore_layered(self,combined,index):
        plans={}
        for name,(keys,targets) in combined.items():
            if not keys:continue
            c=self.restore_codecs[name];entries=self.hbm.snapshot([self._key(name,k) for k in keys])
            pairs=[(off,row) for (off,_,size),rows in zip(entries,targets) for row in rows]
            if any(size!=c.payload_bytes for _,_,size in entries):raise ValueError('HBM packet geometry')
            pairs=self.direct[name].validate(self.hbm.buffer,pairs)
            # Keep descriptors fixed until all 48 layer launches have consumed them.
            if len(pairs)>16384:raise ValueError('Layered descriptor capacity exceeded')
            plans[name]=[(self.direct[name].upload_pairs(pairs[i:i+8192]),min(8192,len(pairs)-i)) for i in range(0,len(pairs),8192)]
        for layer in range(48):
            name=self.layer_kind[layer]
            for pairs,count in plans.get(name,[]):
                with self.timings.span('restore_layer',self.stream,object_kind=name,layer=layer,objects=count):
                    self.direct[name].launch_pairs(self.hbm.buffer,pairs,count,layer)
            event=torch.cuda.Event();event.record(self.stream)
            self.layer_done_counter.complete_event(index,layer,event)

    def _restore_queued(self,queued,index):
        started=time.monotonic_ns();success=False;published=False
        try:
            torch.cuda.set_device(self.device)
            if self.failed:raise RuntimeError('Adapter has been poisoned by an earlier failure')
            items=[(rid,*self._transfers(transfers)) for rid,(transfers,_) in queued.items()]
            with torch.cuda.stream(self.stream):plan=prepare_batch_indices(items,self.full_entry,self.index_workspaces)
            combined={'kv':([],[]),'state':([],[])}
            for rid,kv,state in items:
                if kv:
                    combined['kv'][0].extend(kv.keys);combined['kv'][1].extend([[r] for r in plan.full[rid]])
                if state:
                    combined['state'][0].extend(state.keys);combined['state'][1].append(plan.state[rid])
            if self.layerwise:
                self._restore_layered(combined,index);published=True
            else:
                self._restore_groups([(n,k,t) for n,(k,t) in combined.items() if k])
                event=torch.cuda.Event();event.record(self.stream)
                for layer in range(48):self.layer_done_counter.complete_event(index,layer,event)
                published=True
            # Ownership release waits for physical writes; model consumers use GPU event waits.
            self.stream.synchronize();self.copy_stream.synchronize();success=True
            self._event('get',requests={rid:len(kv.keys)*64 if kv else 0 for rid,kv,_ in items},
                        checkpoints={rid:len(state.keys) if state else 0 for rid,_,state in items},
                        payload_bytes={rid:(self._actual_payload('kv',kv.keys) if kv else 0)+(self._actual_payload('state',state.keys) if state else 0) for rid,kv,state in items},
                        state_only_prefix=[rid for rid,kv,state in items if state and not kv],
                        elapsed_ms=(time.monotonic_ns()-started)/1e6,async_batch=index,layerwise=self.layerwise)
        except BaseException as error:
            self.failed=True;self._fence(self.copy_stream,self.stream)
            self.layer_done_counter.fail(index,error);self._event('get_failed',rids=list(queued),error=str(error))
            logger.exception('Hybrid cache restore failed')
        finally:
            self.timings.finish()
            for rid in queued:self.leases.release(rid)
            self.inflight={};self.completed_loads.append((list(queued),success))

    def reset(self):
        for job in ([self._active_future] if self._active_future is not None else [])+list(self._save_futures):
            try:job.result()
            except BaseException as error:self.failed=True;logger.error('Worker failed while draining: %s',error)
        self._save_futures.clear()
        for rid in list(self.pending):self.cancel_queued_load(rid)
        self._fence(self.stream,self.copy_stream,self.encode_stream,self.save_copy_stream)
        self.leases.clear();self.completed_loads.clear();self.completed_offloads.clear();self.layer_done_counter.reset()
        self._event('reset',outstanding_leases=len(self.leases.requests),evictions_total=self.hbm.evictions if self.hbm else 0,
                    resident_bytes=(self.hbm.buffer.numel()-self.hbm.total_free) if self.hbm else 0)

    def close(self):
        self.reset();self.load_worker.shutdown(wait=True);self.save_worker.shutdown(wait=True)
        if self.ssd:self.ssd.close()
        for c in list(self.codecs.values())+list(self.restore_codecs.values()):c.close()
        self.event_writer.close()
