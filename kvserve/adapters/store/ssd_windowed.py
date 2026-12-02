"""Windowed projected reads amortize I/O and descriptor launches across layers."""
import os
import torch
from gpu_indices import DeviceRows
from gpu_pipeline import prepare_pairs
from ssd_ranges import layer_ranges
from ssd_projected import projected_future
from pitched_copy import copy_packet_ranges
from composed_arena import ComposedArena

def merge_spans(parts):
    result=[]
    for off,n in sorted(parts):
        if result and off<=result[-1][0]+result[-1][1]:
            start,old=result.pop();result.append((start,max(start+old,off+n)-start))
        else:result.append((off,n))
    return result

def restore_windowed(x,combined,index):
    width=int(os.environ.get('KVSERVE_SSD_LAYER_WINDOW','8'))
    if width not in (4,8,12,16,24,48):raise ValueError('Unsupported SSD layer window')
    normalized={}
    for name,value in combined.items():
        if len(value)==3:
            keys,rows,counts=value;rows.check();normalized[name]=(keys,rows,counts)
        else:
            keys,targets=value;seen={};out_keys=[];out_targets=[]
            for key,values in zip(keys,targets):
                fresh=[]
                for row in values:
                    if type(row)!=int or not 0<=row<x.direct[name].rows:raise ValueError('Invalid projected target')
                    if row in seen and seen[row]!=key:raise ValueError('Conflicting projected target')
                    if row not in seen:seen[row]=key;fresh.append(row)
                if fresh:out_keys.append(key);out_targets.append(fresh)
            normalized[name]=(out_keys,[r for group in out_targets for r in group],[len(group) for group in out_targets])
    # Header validation for every object precedes any target write.
    for name,(keys,_,_) in normalized.items():
        decoder=x.direct[name]
        if isinstance(decoder,ComposedArena):
            for first in range(0,len(keys),x.widths[name]):
                part=keys[first:first+x.widths[name]]
                host=projected_future(x,name,part,0,[(0,4096)]).result()
                decoder.codec.validate_host(host,[(i,0) for i in range(len(part))])
    states={};counters={n:0 for n in normalized}
    for first_layer in range(0,48,width):
        window=range(first_layer,min(first_layer+width,48))
        for name in sorted(normalized,key=lambda n:0 if n=='state' else 1):
            keys,rows,counts=normalized[name]
            if not keys:continue
            decoder=x.direct[name];layers=tuple(layer for layer in window if x.layer_kind[layer]==name)
            if not layers:continue
            spans=merge_spans([span for layer in layers for span in layer_ranges(decoder,layer)])
            chunks=[];at=0
            for first in range(0,len(keys),x.widths[name]):
                part=keys[first:first+x.widths[name]];numbers=counts[first:first+x.widths[name]];n=sum(numbers)
                target=rows.slice(at,at+n) if isinstance(rows,DeviceRows) else rows[at:at+n]
                chunks.append((part,target,numbers));at+=n
            jobs=[];pending={}
            def submit(i):
                part,_,_=chunks[i];slot=counters[name]%x.receive_depth;counters[name]+=1
                if (name,slot) in states:states[(name,slot)][0].synchronize()
                job=projected_future(x,name,part,slot,spans);jobs.append(job);pending[i]=(job,slot)
            try:
                for i in range(min(len(chunks),x.receive_depth)):submit(i)
                for i,(part,target,numbers) in enumerate(chunks):
                    job,slot=pending.pop(i);host=job.result();wire=x.receive[name][slot]
                    if (name,slot) in states:x.copy_stream.wait_event(states[(name,slot)][1])
                    copied=copy_packet_ranges(wire,host,x.copy_stream,spans);x.stream.wait_event(copied)
                    offsets=[source*decoder.payload_bytes for source,n in enumerate(numbers) for _ in range(n)]
                    pairs=prepare_pairs(decoder,wire,offsets,target,headers=False) if isinstance(target,DeviceRows) else decoder.upload_pairs(list(zip(offsets,target)))
                    if isinstance(decoder,ComposedArena):
                        for layer in layers:decoder.launch_pairs(wire,pairs,len(offsets),layer)
                    else:decoder.launch_pairs(wire,pairs,len(offsets),layers)
                    done=torch.cuda.Event();done.record(x.stream);states[(name,slot)]=(copied,done)
                    if i+x.receive_depth<len(chunks):submit(i+x.receive_depth)
            except BaseException:
                for job in jobs:
                    try:job.result()
                    except BaseException:pass
                x._fence(x.stream,x.copy_stream);raise
            ready=torch.cuda.Event();ready.record(x.stream)
            for layer in layers:x.layer_done_counter.complete_event(index,layer,ready)
        for layer in window:
            if not x.layer_done_counter.futures[index][layer].done():
                ready=torch.cuda.Event();ready.record(x.stream);x.layer_done_counter.complete_event(index,layer,ready)
