"""Storage metadata stays on CPU; every dynamic model source/target row stays on GPU."""
import time
from types import SimpleNamespace
import torch
from gpu_indices import DeviceRows
from composed_arena import ComposedArena
from pitched_copy import copy_packet_ranges

def offload_gpu(x,transfers):
    if x.failed:return False
    kv,state=x._transfers(transfers)
    if state and len(state.keys)!=state.device_indices.numel():raise ValueError('State source/key mismatch')
    bank=x.source_banks.get();manager=x.source_indices[bank]
    try:
        x.encode_stream.wait_stream(torch.cuda.current_stream(x.device))
        plan=manager.prepare([('source',kv,state)])
        rows=plan.full.get('source');state_rows=plan.state.get('source')
        ready=torch.cuda.Event();ready.record(x.encode_stream)
        snapshot_kv=SimpleNamespace(keys=tuple(kv.keys)) if kv else None
        snapshot_state=SimpleNamespace(keys=tuple(state.keys)) if state else None
        x.save_slots.acquire();ownership={'reported':False}
        try:job=x.save_worker.submit(x._save,snapshot_kv,snapshot_state,rows,state_rows,ready,ownership)
        except BaseException:x.save_slots.release();raise
    except BaseException:x.source_banks.put(bank);raise
    def settled(future):
        try:
            if (future.cancelled() or future.exception() is not None) and not ownership['reported']:
                x.failed=True;ownership['reported']=True;x.completed_offloads.append(False);x.save_slots.release()
        finally:x.source_banks.put(bank)
    job.add_done_callback(settled);x._save_futures.append(job)
    while x._save_futures and x._save_futures[0].done():x._save_futures.popleft()
    return True

def put_gpu(x,name,keys,rows):
    if len(keys)!=len(rows):raise ValueError('GPU source rows/key mismatch')
    rows.check();c=x.codecs[name];encoder=x.arena_encoders[name]
    found=x._exists(name,keys);unique={}
    for i,(key,exists) in enumerate(zip(keys,found)):
        if not exists and key not in unique:unique[key]=i
    pending=list(unique.items());saved=0
    if x.hbm:
        capacity=x.hbm.buffer.numel()//((c.payload_bytes+4095)//4096*4096)
        if not capacity:raise ValueError('Object exceeds HBM arena')
        width=min(x.put_widths[name],capacity)
        for first in range(0,len(pending),width):
            batch=pending[first:first+width];typed=[x._key(name,k) for k,_ in batch]
            reserved=x.hbm.reserve_many(typed,c.payload_bytes)
            try:
                encoder.encode_gpu(x.hbm.buffer,[reserved[k][0] for k in typed],rows,[i for _,i in batch])
                x.encode_stream.synchronize();x.hbm.publish(reserved);saved+=len(batch)
            except BaseException:x._fence(x.encode_stream);x.hbm.rollback(reserved);raise
        return saved,0
    futures=[None,None];jobs=[]
    try:
        for first in range(0,len(pending),x.put_widths[name]):
            batch=pending[first:first+x.put_widths[name]];slot=(first//x.put_widths[name])%2
            if futures[slot] is not None:saved+=futures[slot].result();futures[slot]=None
            host=x.host[name][slot];copied=None
            encode_width=min(x.widths[name],x.wire[name].shape[0])
            for offset in range(0,len(batch),encode_width):
                part=batch[offset:offset+encode_width]
                previous=getattr(x,'_last_save_copy',None)
                if previous is not None:x.encode_stream.wait_event(previous)
                encoder.encode_gpu(x.wire[name],[i*c.payload_bytes for i in range(len(part))],rows,[i for _,i in part])
                ready=torch.cuda.Event();ready.record(x.encode_stream)
                with torch.cuda.stream(x.save_copy_stream):
                    x.save_copy_stream.wait_event(ready)
                    host[offset:offset+len(part)].copy_(x.wire[name][:len(part)],non_blocking=True)
                    copied=torch.cuda.Event();copied.record(x.save_copy_stream)
                x._last_save_copy=copied
            copied.synchronize()
            future=x.ssd.submit_put(name,[x._key(name,k) for k,_ in batch],host[:len(batch)])
            futures[slot]=future;jobs.append(future)
        for future in futures:
            if future is not None:saved+=future.result()
        return saved,0
    except BaseException:
        x._fence(x.encode_stream,x.save_copy_stream)
        for future in jobs:
            try:future.result()
            except BaseException:pass
        raise

def combined_gpu(x,items):
    plan=x.gpu_indices.prepare(items);keys={'kv':[],'state':[]};counts={'kv':[],'state':[]}
    for rid,kv,state in items:
        if kv:keys['kv'].extend(kv.keys);counts['kv'].extend([1]*len(kv.keys))
        if state:
            if len(state.keys)!=1:raise ValueError('Restore requires one checkpoint per request')
            keys['state'].extend(state.keys);counts['state'].append(len(plan.state[rid]))
    full_count=sum(counts['kv']);state_count=sum(counts['state'])
    raw={'kv':DeviceRows(x.gpu_indices.rows[:full_count],x.gpu_indices.limits['kv'],x.gpu_indices,x.gpu_indices.generation),
         'state':DeviceRows(x.gpu_indices.rows[full_count:full_count+state_count],x.gpu_indices.limits['state'],x.gpu_indices,x.gpu_indices.generation)}
    bindings={n:([key for key,cnt in zip(keys[n],counts[n]) for _ in range(cnt)],raw[n]) for n in keys}
    winner=x.gpu_indices.bind(bindings)
    return {n:(keys[n],winner[n],counts[n]) for n in keys}

def prepare_pairs(decoder,arena,offsets,rows,positions=None,headers=True):
    if isinstance(decoder,ComposedArena):return decoder.prepare_gpu(arena,offsets,rows,positions,check_headers=headers)
    return decoder.prepare_gpu(arena,offsets,rows,positions)

def resident_gpu(x,combined,index):
    plans={}
    for name,(keys,rows,counts) in combined.items():
        if not keys:continue
        entries=x.hbm.snapshot([x._key(name,k) for k in keys]);decoder=x.direct[name]
        if any(n!=decoder.payload_bytes for _,_,n in entries):raise ValueError('Wrong resident packet size')
        offsets=[off for (off,_,_),count in zip(entries,counts) for _ in range(count)]
        if len(offsets)>16384:raise ValueError('Resident GPU descriptor plan exceeds capacity')
        plans[name]=[(prepare_pairs(decoder,x.hbm.buffer,offsets[i:i+8192],rows.slice(i,min(i+8192,len(rows)))),min(8192,len(rows)-i)) for i in range(0,len(rows),8192)]
    if x.layerwise:
        for layer in range(48):
            name=x.layer_kind[layer]
            for pairs,n in plans.get(name,[]):x.direct[name].launch_pairs(x.hbm.buffer,pairs,n,layer)
            ready=torch.cuda.Event();ready.record(x.stream);x.layer_done_counter.complete_event(index,layer,ready)
    else:
        for name,parts in plans.items():
            for pairs,n in parts:x.direct[name].launch_pairs(x.hbm.buffer,pairs,n)
        ready=torch.cuda.Event();ready.record(x.stream)
        for layer in range(48):x.layer_done_counter.complete_event(index,layer,ready)

def ssd_bulk_gpu(x,combined,index):
    parts=[]
    for name,(keys,rows,counts) in combined.items():
        chunks=[];at=0;width=x.widths[name]
        for first in range(0,len(keys),width):
            subset=keys[first:first+width];numbers=counts[first:first+width];n=sum(numbers)
            chunks.append((name,subset,rows.slice(at,at+n),numbers));at+=n
        parts.append(chunks)
    chunks=[p[i] for i in range(max((len(p) for p in parts),default=0)) for p in parts if i<len(p)]
    counts={n:0 for n in combined};states={};futures={};jobs=[]
    def submit(i):
        name,keys,_,_=chunks[i];slot=counts[name]%x.receive_depth;counts[name]+=1
        if (name,slot) in states:states[(name,slot)][0].synchronize()
        future=x.ssd.submit(name,[x._key(name,k) for k in keys],slot);futures[i]=(future,slot);jobs.append(future)
    try:
        for i in range(min(x.receive_depth,len(chunks))):submit(i)
        for i,(name,keys,rows,numbers) in enumerate(chunks):
            future,slot=futures.pop(i);host=future.result();decoder=x.direct[name];wire=x.receive[name][slot]
            if isinstance(decoder,ComposedArena):decoder.codec.validate_host(host,[(i,0) for i in range(len(keys))])
            if (name,slot) in states:x.copy_stream.wait_event(states[(name,slot)][1])
            copied=copy_packet_ranges(wire,host,x.copy_stream);x.stream.wait_event(copied)
            offsets=[source*decoder.payload_bytes for source,n in enumerate(numbers) for _ in range(n)]
            pairs=prepare_pairs(decoder,wire,offsets,rows,headers=False);decoder.launch_pairs(wire,pairs,len(offsets))
            done=torch.cuda.Event();done.record(x.stream);states[(name,slot)]=(copied,done)
            if i+x.receive_depth<len(chunks):submit(i+x.receive_depth)
    except BaseException:
        for job in jobs:
            try:job.result()
            except BaseException:pass
        x._fence(x.stream,x.copy_stream);raise
    ready=torch.cuda.Event();ready.record(x.stream)
    for layer in range(48):x.layer_done_counter.complete_event(index,layer,ready)

def restore_gpu_queued(x,queued,index):
    torch.cuda.set_device(x.device);success=False;start=time.monotonic_ns()
    try:
        if x.failed:raise RuntimeError('Poisoned adapter')
        items=[(rid,*x._transfers(transfers)) for rid,(transfers,_) in queued.items()]
        combined=combined_gpu(x,items)
        if x.hbm:resident_gpu(x,combined,index)
        elif x.ssd_projected:
            if int(__import__('os').environ.get('KVSERVE_SSD_LAYER_WINDOW','1'))>1:
                from ssd_windowed import restore_windowed
                restore_windowed(x,combined,index)
            else:
                from ssd_projected_gpu import restore_projected_gpu
                restore_projected_gpu(x,combined,index)
        else:ssd_bulk_gpu(x,combined,index)
        x.stream.synchronize();x.copy_stream.synchronize();success=True
        x._event('get_gpu_indexed',rids=list(queued),model_index_d2h_bytes=0,verdict_d2h_bytes=8,elapsed_ms=(time.monotonic_ns()-start)/1e6)
    except BaseException as error:
        x.failed=True;x._fence(x.stream,x.copy_stream);x.layer_done_counter.fail(index,error)
        x._event('get_failed',rids=list(queued),error=str(error))
    finally:
        x.timings.finish()
        for rid in queued:x.leases.release(rid)
        x.inflight={};x.completed_loads.append((list(queued),success))
