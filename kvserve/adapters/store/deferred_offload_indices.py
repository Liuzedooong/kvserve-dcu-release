"""Snapshot dynamic index tensors on producer stream; resolve them in the save worker."""
import json,queue,os
from pathlib import Path
from types import SimpleNamespace
import torch

class DeferredOffloadIndices:
    def __init__(self,owner,context):
        self.owner=owner;self.original=owner.offload;self.default_enabled=os.environ.get('KVSERVE_DEFERRED_INDICES','0')=='1';self.enabled=self.default_enabled;self.calls=0
        self.banks=[dict(full=torch.empty(context,dtype=torch.int64,device=owner.device),state=torch.empty(8192,dtype=torch.int64,device=owner.device)) for _ in range(2)]
        self.free=queue.Queue(2)
        for i in range(2):self.free.put(i)
        self.bytes=sum(t.nbytes for b in self.banks for t in b.values())
        owner.offload=self.offload
        owner._event('deferred_indices_bound',workspace_bytes=self.bytes,banks=2,enabled=False)
    def apply(self):
        # Future.result can return just before its done callback returns a bank.
        held=[]
        try:
            for _ in range(2):held.append(self.free.get(timeout=5))
            if len(set(held))!=2:raise RuntimeError('Repeated source snapshot bank')
        except queue.Empty:raise RuntimeError('Source snapshot bank did not retire after drain')
        finally:
            for bank in held:self.free.put(bank)
        p=Path('/control/deferred-indices.json')
        x=json.loads(p.read_text()) if p.exists() else {'enabled':self.default_enabled,'case_id':'default'}
        if set(x)!={'enabled','case_id'} or type(x['enabled'])!=bool or not isinstance(x['case_id'],str):raise ValueError('Invalid deferred-index control')
        self.enabled=x['enabled']
        self.owner._event('deferred_indices_config',case_id=x['case_id'],enabled=self.enabled,calls=self.calls,workspace_bytes=self.bytes)
    def offload(self,transfers):
        o=self.owner
        if not self.enabled:return self.original(transfers)
        if o.failed:return False
        kv,state=o._transfers(transfers)
        if not kv and not state:return self.original(transfers)
        sources=[v.device_indices for v in (kv,state) if v is not None]
        if any(v.ndim!=1 or not v.is_contiguous() for v in sources):return self.original(transfers)
        if any(v.dtype not in (torch.int32,torch.int64) for v in sources):raise ValueError('Invalid source index dtype')
        nk=kv.device_indices.numel() if kv else 0;ns=state.device_indices.numel() if state else 0
        if kv and nk!=len(kv.keys)*64:raise ValueError('Incomplete source FULL pages')
        if state and ns!=len(state.keys):raise ValueError('State source/key mismatch')
        if nk>self.banks[0]['full'].numel() or ns>self.banks[0]['state'].numel():return self.original(transfers)
        o.save_slots.acquire();bank=self.free.get();keep=[]
        try:
            torch.cuda.set_device(o.device);stream=torch.cuda.current_stream(o.device)
            for kind,source in (('full',kv),('state',state)):
                if source is None:continue
                x=source.device_indices.reshape(-1)
                if x.device.type=='cpu':x=x.clone()
                keep.append(x);self.banks[bank][kind][:x.numel()].copy_(x,non_blocking=True)
            ready=torch.cuda.Event();ready.record(stream)
            k=SimpleNamespace(keys=tuple(kv.keys)) if kv else None;s=SimpleNamespace(keys=tuple(state.keys)) if state else None
            ownership={'reported':False}
            job=o.save_worker.submit(self.worker,bank,k,s,nk,ns,ready,ownership,keep)
        except BaseException:
            try:torch.cuda.current_stream(o.device).synchronize()
            finally:self.free.put(bank);o.save_slots.release()
            raise
        def settled(f):
            try:
                if (f.cancelled() or f.exception() is not None) and not ownership['reported']:
                    o.failed=True;ownership['reported']=True;o.completed_offloads.append(False);o.save_slots.release()
            finally:self.free.put(bank)
        job.add_done_callback(settled);o._save_futures.append(job)
        while o._save_futures and o._save_futures[0].done():o._save_futures.popleft()
        self.calls+=1;return True
    def worker(self,bank,kv,state,nk,ns,ready,ownership,keep):
        o=self.owner;torch.cuda.set_device(o.device)
        try:
            with torch.cuda.stream(o.encode_stream):
                o.encode_stream.wait_event(ready)
                rows=o.full_entry.prepare_locations(self.banks[bank]['full'][:nk]) if kv else []
                state_rows=self.banks[bank]['state'][:ns].tolist() if state else []
                if state and len(state_rows)!=len(state.keys):raise ValueError('Deferred source state mismatch')
                return o._save(kv,state,rows,state_rows,ready,ownership)
        except BaseException as e:
            o.failed=True;o._event('put_failed',stage='deferred_source_indices',error=str(e));raise
