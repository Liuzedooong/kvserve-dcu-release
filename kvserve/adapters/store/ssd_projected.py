"""Bounded per-layer SSD restoration using the EXISTING whole-packet file format."""
import torch
from ssd_ranges import layer_ranges,read_registered
from pitched_copy import copy_packet_ranges
from composed_arena import ComposedArena

def projected_future(linker,name,keys,slot,spans):
    io=linker.ssd;unit=__import__('original_ssd_backend').align(io.sizes[name])
    host=io.staging[name][slot][:len(keys)*unit].view(len(keys),unit)
    cached=[linker._active_prefetched.get((name,linker._key(name,key))) for key in keys]
    if cached and all(value is not None for value in cached):
        if all(t.data_ptr()==cached[0].data_ptr()+i*unit and t.untyped_storage().data_ptr()==cached[0].untyped_storage().data_ptr() for i,t in enumerate(cached)):
            from concurrent.futures import Future
            result=Future();result.set_result(cached[0].as_strided((len(keys),io.sizes[name]),(unit,1)))
            return result
        def assemble():
            for i,value in enumerate(cached):
                for offset,n in spans:
                    end=min(offset+n,io.sizes[name])
                    if end>offset:host[i,offset:end].copy_(value[offset:end])
            return host[:,:io.sizes[name]]
        return io.executor.submit(assemble)
    return io.executor.submit(read_registered,io,name,[linker._key(name,key) for key in keys],host,spans,False)

def restore_projected(linker,combined,index):
    # combined is the original CPU-index plan. A GPU-row variant is routed separately.
    io=linker.ssd;stream=linker.stream;copy=linker.copy_stream
    checked={}
    for name,(keys,targets) in combined.items():
        if len(keys)!=len(targets):raise ValueError('Projection key/target count mismatch')
        owner={};out_keys=[];out_targets=[]
        for key,rows in zip(keys,targets):
            fresh=[]
            for row in rows:
                if type(row)!=int or not 0<=row<linker.direct[name].rows:raise ValueError('Invalid projected model target')
                if row in owner:
                    if owner[row]!=key:raise ValueError('Conflicting projected model targets')
                else:owner[row]=key;fresh.append(row)
            if fresh:out_keys.append(key);out_targets.append(fresh)
        checked[name]=(out_keys,out_targets)
    combined=checked
    # Validate all framed packet headers before allowing any model layer to run.
    for name,(keys,targets) in combined.items():
        if not keys or not isinstance(linker.direct[name],ComposedArena):continue
        decoder=linker.direct[name]
        for first in range(0,len(keys),linker.widths[name]):
            subset=keys[first:first+linker.widths[name]];count=len(subset)
            host=projected_future(linker,name,subset,0,[(0,4096)]).result()
            decoder.codec.validate_host(host,[(i,0) for i in range(count)])
    states={};counters={n:0 for n in combined}
    for layer in range(48):
        name=linker.layer_kind[layer];keys,targets=combined[name];decoder=linker.direct[name]
        spans=layer_ranges(decoder,layer);width=linker.widths[name];unit=__import__('original_ssd_backend').align(io.sizes[name])
        chunks=[(keys[i:i+width],targets[i:i+width]) for i in range(0,len(keys),width)]
        futures={};jobs=[]
        def submit(i):
            subset,_=chunks[i];slot=counters[name]%linker.receive_depth;counters[name]+=1
            previous=states.get((name,slot))
            if previous is not None:previous[0].synchronize()
            future=projected_future(linker,name,subset,slot,spans)
            futures[i]=(future,slot);jobs.append(future)
        try:
            for i in range(min(linker.receive_depth,len(chunks))):submit(i)
            for i,(subset,destinations) in enumerate(chunks):
                future,slot=futures.pop(i);host=future.result();wire=linker.receive[name][slot]
                if (name,slot) in states:copy.wait_event(states[(name,slot)][1])
                copied=copy_packet_ranges(wire,host,copy,spans);stream.wait_event(copied)
                entries=[(source*decoder.payload_bytes,row) for source,rows in enumerate(destinations) for row in rows]
                if entries:
                    pairs=decoder.upload_pairs(entries)
                    decoder.launch_pairs(wire,pairs,len(entries),layer)
                decoded=torch.cuda.Event();decoded.record(stream);states[(name,slot)]=(copied,decoded)
                if i+linker.receive_depth<len(chunks):submit(i+linker.receive_depth)
            ready=torch.cuda.Event();ready.record(stream);linker.layer_done_counter.complete_event(index,layer,ready)
            linker._event('ssd_layer_ready',layer=layer,component=name,objects=len(keys))
        except BaseException:
            for job in jobs:
                try:job.result()
                except BaseException:pass
            linker._fence(copy,stream);raise
