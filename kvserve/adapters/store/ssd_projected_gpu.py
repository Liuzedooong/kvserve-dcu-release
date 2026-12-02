"""Layer-projected SSD reads with no dynamic target-row download."""
import torch
from composed_arena import ComposedArena
from ssd_ranges import layer_ranges
from ssd_projected import projected_future
from pitched_copy import copy_packet_ranges
from gpu_pipeline import prepare_pairs

def restore_projected_gpu(x,combined,index):
    for name,(keys,_,_) in combined.items():
        decoder=x.direct[name]
        if not isinstance(decoder,ComposedArena):continue
        for first in range(0,len(keys),x.widths[name]):
            part=keys[first:first+x.widths[name]]
            host=projected_future(x,name,part,0,[(0,4096)]).result()
            decoder.codec.validate_host(host,[(i,0) for i in range(len(part))])
    states={};counters={n:0 for n in combined}
    for layer in range(48):
        name=x.layer_kind[layer];keys,rows,counts=combined[name];decoder=x.direct[name]
        spans=layer_ranges(decoder,layer);width=x.widths[name];chunks=[];at=0
        for first in range(0,len(keys),width):
            part=keys[first:first+width];numbers=counts[first:first+width];n=sum(numbers)
            chunks.append((part,rows.slice(at,at+n),numbers));at+=n
        futures={};jobs=[]
        def submit(i):
            part,_,_=chunks[i];slot=counters[name]%x.receive_depth;counters[name]+=1
            if (name,slot) in states:states[(name,slot)][0].synchronize()
            future=projected_future(x,name,part,slot,spans);futures[i]=(future,slot);jobs.append(future)
        try:
            for i in range(min(x.receive_depth,len(chunks))):submit(i)
            for i,(part,target_rows,numbers) in enumerate(chunks):
                future,slot=futures.pop(i);host=future.result();wire=x.receive[name][slot]
                if (name,slot) in states:x.copy_stream.wait_event(states[(name,slot)][1])
                copied=copy_packet_ranges(wire,host,x.copy_stream,spans);x.stream.wait_event(copied)
                offsets=[source*decoder.payload_bytes for source,n in enumerate(numbers) for _ in range(n)]
                pairs=prepare_pairs(decoder,wire,offsets,target_rows,headers=False)
                decoder.launch_pairs(wire,pairs,len(offsets),layer)
                done=torch.cuda.Event();done.record(x.stream);states[(name,slot)]=(copied,done)
                if i+x.receive_depth<len(chunks):submit(i+x.receive_depth)
            ready=torch.cuda.Event();ready.record(x.stream);x.layer_done_counter.complete_event(index,layer,ready)
        except BaseException:
            for job in jobs:
                try:job.result()
                except BaseException:pass
            x._fence(x.stream,x.copy_stream);raise
