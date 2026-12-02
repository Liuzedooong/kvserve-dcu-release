"""Follow-up features over the frozen 2026-11-19 adapter; independently selectable."""
from parent_completed import *
from parent_completed import Qwen38Linker as CompletedLinker
from gpu_indices import GPUIndices,DeviceRows
from request_prefetch import RequestPrefetch
from ssd_ranges import read_registered
from ssd_projected import restore_projected
from original_ssd_backend import align
import queue
from concurrent.futures import Future
from numa_transport import TransportLocality

class Qwen38Linker(CompletedLinker):
    def __init__(self,*args,**kwargs):
        self.prefetch=None;self._active_prefetched={}
        with TransportLocality() as locality:
            super().__init__(*args,**kwargs)
            enabled=os.environ.get('KVSERVE_REQUEST_PREFETCH','0')=='1' and self.scene=='ssd' and self.arm in ('int4','composed','mixhq')
            if enabled:
                self.prefetch=RequestPrefetch(self.ssd,self.leases,self._event,
                    max_requests=16,max_bytes=int(os.environ.get('KVSERVE_PREFETCH_BYTES',str(2<<30))))
                self._ssd_submit_base=self.ssd.submit;self.ssd.submit=self._submit_prefetched
        self.transport_locality=locality.info
        self._event('transport_locality',**locality.info)
        self._event('followup_bound',gpu_indices=self.gpu_index_mode,ssd_projected=self.ssd_projected,
                    request_prefetch=enabled,transport_host_bytes=self.prefetch.max_bytes if self.prefetch else 0)

    def _build_followup(self,server_args,groups,full_ids,state_ids):
        self.followup_full_ids=full_ids;self.followup_state_ids=state_ids
        self.encode_widths=dict(self.widths)
        # RAW uses the same byte-exact ObjectCodec kernel, but no longer
        # serializes every H2D/restore through its immutable staging wire.
        if self.scene=='ssd' and self.arm=='raw':
            from direct_raw_restore import DirectRawRestore
            for name in ('kv','state'):
                self.direct[name]=DirectRawRestore(self.restore_codecs[name],self.stream)
            from types import MethodType
            from raw_ssd_pipeline import restore_raw_groups
            self._restore_groups=MethodType(restore_raw_groups,self)
        read_width=int(os.environ.get('KVSERVE_SSD_KV_WIDTH','8'))
        if read_width not in (8,16,32,64,128):raise ValueError('Unsupported SSD KV receive width')
        if self.scene=='ssd' and read_width!=8 and 'kv' in self.direct:
            self.widths['kv']=read_width
            self.receive['kv']=[torch.empty((read_width,self.codecs['kv'].payload_bytes),dtype=torch.uint8,device=self.device) for _ in range(self.receive_depth)]
        if self.scene=='ssd' and self.arm=='raw':
            self._event('raw_receive_pipeline',byte_exact=True,kv_width=self.widths['kv'],state_width=self.widths['state'],receive_depth=self.receive_depth,read_lookahead_per_component=2)
        self.gpu_index_mode=os.environ.get('KVSERVE_GPU_INDICES','0')=='1' and self.arm in ('int4','composed','mixhq')
        if self.gpu_index_mode and not all(n in self.direct for n in ('kv','state')):
            raise ValueError('GPU indices require both direct component decoders')
        self.gpu_indices=None
        self.source_indices=[];self.source_banks=queue.Queue(2)
        if self.gpu_index_mode:
            full_rows=min(t.shape[0] for _,ts,_ in groups['kv'] for t in ts)
            state_rows=min(t.shape[0] for _,ts,_ in groups['state'] for t in ts)
            self.gpu_indices=GPUIndices(self.index_workspaces,self.stream,full_rows,state_rows)
            for bank in range(2):
                workspace={'full':torch.empty(server_args.context_length,dtype=torch.int64,device=self.device),
                    'rows_gpu':torch.empty(server_args.context_length//64+8192,dtype=torch.int64,device=self.device),
                    'state':torch.empty(0,dtype=torch.int64,device=self.device)}
                self.source_indices.append(GPUIndices(workspace,self.encode_stream,full_rows,state_rows,can_bind=False))
                self.source_banks.put(bank)
        self.ssd_projected=os.environ.get('KVSERVE_SSD_LAYERWISE','0')=='1' and self.scene=='ssd' and all(n in self.direct for n in ('kv','state'))
        if self.ssd_projected:
            self.direct['kv'].configure_layers(full_ids);self.direct['state'].configure_layers(state_ids)
            for decoder in self.direct.values():
                if hasattr(decoder,'configure_windows'):decoder.configure_windows()

    def offload(self,transfers):
        if self.gpu_index_mode:
            from gpu_pipeline import offload_gpu
            return offload_gpu(self,transfers)
        return super().offload(transfers)

    def _put(self,name,keys,rows):
        if isinstance(rows,DeviceRows):
            from gpu_pipeline import put_gpu
            return put_gpu(self,name,keys,rows)
        return super()._put(name,keys,rows)

    def _restore_gpu_queued(self,queued,index):
        from gpu_pipeline import restore_gpu_queued
        return restore_gpu_queued(self,queued,index)

    def waiting_queue_prefetch_enabled(self):return self.prefetch is not None

    def disable_waiting_queue_prefetch(self):
        if self.prefetch:self.prefetch.close();self.prefetch=None

    def submit_host_prefetch(self,rid,transfers):
        if not self.prefetch:return False
        kv,state=self._transfers(transfers)
        groups={n:[self._key(n,k) for k in transfer.keys] for n,transfer in [('kv',kv),('state',state)] if transfer is not None}
        return self.prefetch.submit(rid,groups)

    def get_host_prefetch_status(self,rid):return self.prefetch.status(rid) if self.prefetch else None
    def revalidate_host_prefetch(self,rid):return bool(self.prefetch and self.prefetch.valid(rid))
    def revalidate_no_prefetch_needed(self,rid):return False
    def claim_ready_host_prefetch(self,rid):return bool(self.prefetch and self.prefetch.claim(rid))
    def cancel_host_prefetch(self,rid):
        if rid in self.inflight and self._active_future is not None:self._active_future.result()
        if self.prefetch:self.prefetch.cancel_ticket(rid)

    def _submit_prefetched(self,name,keys,buffer):
        cached=[self._active_prefetched.get((name,key)) for key in keys]
        if not cached or any(value is None for value in cached):return self._ssd_submit_base(name,keys,buffer)
        unit=align(self.ssd.sizes[name]);size=self.ssd.sizes[name]
        # A request's slab already has registered packet pitch. Return a view;
        # retain the ticket until both H2D and decode streams are fenced.
        if all(t.data_ptr()==cached[0].data_ptr()+i*unit and t.untyped_storage().data_ptr()==cached[0].untyped_storage().data_ptr() for i,t in enumerate(cached)):
            result=Future();result.set_result(cached[0].as_strided((len(keys),size),(unit,1)))
            self._event('prefetch_direct_view',component=name,objects=len(keys),payload_bytes=len(keys)*size)
            return result
        def assemble():
            size=self.ssd.sizes[name];unit=align(size)
            target=self.ssd.packed[name][buffer]
            if target is None:target=self.ssd.staging[name][buffer][:len(keys)*unit].view(len(keys),unit)
            for i,source in enumerate(cached):target[i,:size].copy_(source)
            self._event('prefetch_consumed',component=name,objects=len(keys),payload_bytes=len(keys)*size)
            return target[:len(keys),:size]
        return self.ssd.executor.submit(assemble)

    def _restore_queued(self,queued,index):
        self._active_prefetched=self.prefetch.collect(queued) if self.prefetch else {}
        try:
            if self.gpu_index_mode:return self._restore_gpu_queued(queued,index)
            if not self.ssd_projected:return super()._restore_queued(queued,index)
            torch.cuda.set_device(self.device);success=False;started=time.monotonic_ns()
            try:
                items=[(rid,*self._transfers(transfers)) for rid,(transfers,_) in queued.items()]
                with torch.cuda.stream(self.stream):plan=prepare_batch_indices(items,self.full_entry,self.index_workspaces)
                combined={'kv':([],[]),'state':([],[])}
                for rid,kv,state in items:
                    if kv:combined['kv'][0].extend(kv.keys);combined['kv'][1].extend([[r] for r in plan.full[rid]])
                    if state:combined['state'][0].extend(state.keys);combined['state'][1].append(plan.state[rid])
                if int(os.environ.get('KVSERVE_SSD_LAYER_WINDOW','1'))>1:
                    from ssd_windowed import restore_windowed
                    restore_windowed(self,combined,index)
                else:restore_projected(self,combined,index)
                self.stream.synchronize();self.copy_stream.synchronize();success=True
                self._event('get_projected',rids=list(queued),elapsed_ms=(time.monotonic_ns()-started)/1e6)
            except BaseException as error:
                self.failed=True;self._fence(self.stream,self.copy_stream);self.layer_done_counter.fail(index,error)
                self._event('get_failed',rids=list(queued),error=str(error))
                logger.exception('Projected SSD restoration failed')
            finally:
                self.timings.finish()
                for rid in queued:self.leases.release(rid)
                self.inflight={};self.completed_loads.append((list(queued),success))
        finally:
            self._active_prefetched={}
            if self.prefetch:self.prefetch.finish(queued)

    def cancel_queued_load(self,rid):
        result=super().cancel_queued_load(rid)
        if self.prefetch:self.prefetch.cancel_ticket(rid)
        return result

    def abort_prepared_load(self,rid):
        super().abort_prepared_load(rid)
        if self.prefetch:self.prefetch.cancel_ticket(rid)

    def reset(self):
        if self._active_future is not None:self._active_future.result()
        if self.prefetch:
            with self.prefetch.lock:rids=list(self.prefetch.tickets)
            self.prefetch.finish(rids)
        super().reset()

    def close(self):
        self.reset()
        if self.prefetch:self.prefetch.close()
        super().close()
