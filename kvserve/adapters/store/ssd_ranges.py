"""Leased range reads into a caller-owned aligned pinned packet batch."""
import ctypes
import os
import time
import errno
import torch
from original_ssd_backend import align
from uring_io import read_batch

def aligned_ranges(spans,payload):
    result=[];unit=align(payload)
    for offset,length in sorted(spans):
        if offset<0 or length<=0 or offset+length>payload:raise ValueError('Invalid projection range')
        first=offset//4096*4096;end=min(unit,(offset+length+4095)//4096*4096)
        if result and first<=result[-1][0]+result[-1][1]:
            start,n=result.pop();result.append((start,max(start+n,end)-start))
        else:result.append((first,end-first))
    return result

def layer_ranges(decoder,layer):
    if hasattr(decoder,'layer_cpu_metadata'):
        spans=[]
        for _,_,n,code,scale,mode in decoder.layer_cpu_metadata[layer]:
            if mode==0:spans.append((code,n*2))
            else:spans.extend([(code,n//2),(scale,n//128*4)])
    else:
        ordinal=decoder.layers[layer];c=decoder.codec
        spans=[(80+ordinal*16384,16384),(64+c.frame_bytes+ordinal*256,256),
               (64+c.frame_bytes+c.meta_bytes+ordinal*256,256),(c.core_bytes+ordinal*4096,4096)]
    return aligned_ranges(spans,decoder.payload_bytes)

def read_registered(io,kind,keys,host,spans=None,touch=True):
    size=io.sizes[kind];unit=align(size);b=io.backends[kind]
    if (host.is_cuda or host.dtype!=torch.uint8 or not host.is_pinned() or host.ndim!=2
            or host.shape!=(len(keys),unit) or host.data_ptr()%4096 or host.stride(0)!=unit):
        raise ValueError('Expected caller-owned aligned pinned packet storage')
    spans=spans or [(0,unit)]
    if any(start<0 or n<=0 or start%4096 or n%4096 or start+n>unit for start,n in spans):raise ValueError('Invalid aligned SSD span')
    pinned=[];started=time.monotonic_ns()
    try:
        if io._fault_path and os.path.isfile(io._fault_path):
            with io._fault_lock:
                io._fault_seen+=1
                if io._fault_seen>=io._fault_after and not io._fault_injected:
                    io._fault_injected=True;raise OSError('Deliberate projected SSD read failure')
        with b.lock:
            slots=[]
            for i,key in enumerate(keys):
                slot,n=b.index[key]
                if n!=size or not io.leases.pinned(key):raise ValueError('Unleased projected read')
                io.readers[kind][key]+=1;pinned.append(key);slots.append((slot,i))
        operations=sorted((slot*unit+start,host.data_ptr()+i*unit+start,n) for slot,i in slots for start,n in spans)
        segments=[];last_end=None
        for offset,address,n in operations:
            if segments and last_end==offset and len(segments[-1][1])<64:
                segments[-1][1].append((address,n))
            else:segments.append((offset,[(address,n)]))
            last_end=offset+n
        use_uring=io.engine=='uring' or (io.engine=='auto' and len(segments)>1)
        if use_uring:
            try:
                for first in range(0,len(segments),64):read_batch(b.fd,segments[first:first+64])
            except OSError as error:
                if io.engine!='auto' or error.errno not in (errno.ENOSYS,errno.EPERM,errno.EOPNOTSUPP):raise
                io.engine='preadv';use_uring=False
        if not use_uring:
            for offset,targets in segments:
                vectors=[memoryview((ctypes.c_ubyte*n).from_address(address)).cast('B') for address,n in targets]
                if os.preadv(b.fd,vectors,offset)!=sum(n for _,n in targets):raise IOError('Short projected O_DIRECT read')
        physical=len(keys)*sum(n for _,n in spans);end=time.monotonic_ns()
        with b.lock:
            if touch:
                for key in keys:b.index.move_to_end(key)
            b.stats['read_calls']+=len(segments);b.stats['physical_read_bytes']+=physical;b.stats['read_ns']+=end-started
        io.event('ssd_range_read',object_kind=kind,objects=len(keys),physical_bytes=physical,io_requests=len(segments),elapsed_ns=end-started)
        return host[:,:size]
    finally:
        with b.lock:
            for key in pinned:
                io.readers[kind][key]-=1
                if not io.readers[kind][key]:del io.readers[kind][key]
