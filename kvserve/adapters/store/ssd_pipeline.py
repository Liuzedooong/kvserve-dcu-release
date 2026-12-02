"""Bounded O_DIRECT I/O: short metadata locks, leased reads, batched durable writes."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter
import os
import time
import threading
import errno
import torch
from original_ssd_backend import DirectSSDBackend,align
from async_events import bind_io_thread

class NoRemoteStore:
    def close(self):pass

def aligned_pinned(n):
    base=torch.empty(n+4096,dtype=torch.uint8,pin_memory=True);first=(-base.data_ptr())%4096
    return base,base[first:first+n]

class SSDIO:
    def __init__(self,directory,rank,sizes,leases,event,widths=None,pitched=()):
        self.event=event;self.leases=leases;self.sizes=dict(sizes);self.backends={}
        self.widths=widths or {'kv':8,'state':4}
        self.pitched=set(pitched)
        self.write_widths={'kv':32,'state':4}
        self.depth=int(os.environ.get('KVSERVE_SSD_DEPTH','2'))
        if not 2<=self.depth<=4:raise ValueError('SSD depth must be 2..4')
        self._fault_path=os.environ.get('KVSERVE_AUDIT_FAULT_PATH')
        self._fault_after=int(os.environ.get('KVSERVE_AUDIT_FAIL_READ_NUMBER','3'))
        self._fault_seen=0;self._fault_injected=False;self._fault_lock=threading.Lock()
        self.readers={};self.writer_locks={};self.staging={};self.backing=[];self.packed={};self.write_host={}
        for kind,size in sizes.items():
            root=Path(directory)/f'rank{rank}'/kind;root.mkdir(parents=True,exist_ok=False)
            quota_gib=int(os.environ.get('KVSERVE_SSD_KV_GIB' if kind=='kv' else 'KVSERVE_SSD_STATE_GIB', '16' if kind=='kv' else '8'))
            if quota_gib<=0:raise ValueError('Invalid SSD quota')
            b=DirectSSDBackend(NoRemoteStore(),str(root),quota_gib<<30)
            self.backends[kind]=b;self.readers[kind]=Counter();self.writer_locks[kind]=threading.Lock()
            assert os.O_DIRECT & __import__('fcntl').fcntl(b.fd,__import__('fcntl').F_GETFL)
            self.staging[kind]=[];self.packed[kind]=[]
            for _ in range(self.depth):
                base,view=aligned_pinned(self.widths[kind]*align(size));self.backing.append(base);self.staging[kind].append(view)
                self.packed[kind].append(torch.empty((self.widths[kind],size),dtype=torch.uint8,pin_memory=True) if size%4096 and kind not in self.pitched else None)
            base,view=aligned_pinned(self.write_widths[kind]*align(size));self.backing.append(base);self.write_host[kind]=view
            b.stats.update(fsync_calls=0)
        workers=int(os.environ.get('KVSERVE_SSD_READERS','2'))
        if not 1<=workers<=8:raise ValueError('SSD readers must be 1..8')
        self.executor=ThreadPoolExecutor(max_workers=workers,initializer=bind_io_thread,thread_name_prefix='kv-ssd-read')
        self.write_executor=ThreadPoolExecutor(max_workers=1,initializer=bind_io_thread,thread_name_prefix='kv-ssd-write')
        self.closed=False
        self.engine=os.environ.get('KVSERVE_SSD_ENGINE','preadv')
        if self.engine not in ('preadv','uring','auto'):raise ValueError('Unknown SSD I/O engine')
        if self.engine!='preadv':
            from uring_io import library
            library()
        self.event('ssd_backend_ready',direct_io=True,no_memory_owner=True,async_read=True,widths=self.widths,depth=self.depth,
                   read_workers=workers,engine=self.engine,capacity_by_kind={k:b.max_bytes for k,b in self.backends.items()},pinned_bytes=sum(t.nbytes for t in self.backing)+sum(t.nbytes for ts in self.packed.values() for t in ts if t is not None))
    def exists(self,kind,keys):return self.backends[kind].batch_is_exist(keys)
    def _reserve(self,kind,keys):
        b=self.backends[kind];unit=align(self.sizes[kind]);reserved=[]
        try:
            with b.lock:
                if b.slot_bytes is None:b.slot_bytes=unit
                if b.slot_bytes!=unit:raise ValueError('Mixed packet geometry')
                for position,key in enumerate(keys):
                    if key in b.index:b.index.move_to_end(key);continue
                    if b.free_slots:slot=b.free_slots.pop()
                    elif (b.next_slot+1)*unit<=b.max_bytes:slot=b.next_slot;b.next_slot+=1
                    else:
                        victim=next((k for k in b.index if not self.leases.pinned(k) and not self.readers[kind][k]),None)
                        if victim is None:raise RuntimeError('SSD has no unleased LRU victim')
                        slot,_=b.index.pop(victim);b.stats['evictions']+=1
                    reserved.append((position,key,slot))
            return reserved
        except BaseException:
            with b.lock:b.free_slots.extend(slot for _,_,slot in reserved)
            raise
    def put(self,kind,keys,host):
        if not keys:return 0
        if len(set(keys))!=len(keys):raise ValueError('Duplicate write keys')
        size=self.sizes[kind];b=self.backends[kind];unit=align(size)
        if len(keys)>self.write_widths[kind] or host.shape[0]<len(keys) or host.shape[1]!=size:raise ValueError('Write batch geometry')
        with self.writer_locks[kind]:
            reserved=self._reserve(kind,keys)
            if not reserved:return 0
            try:
                staged=self.write_host[kind][:len(reserved)*unit].view(len(reserved),unit);staged.zero_()
                for i,(position,_,_) in enumerate(reserved):staged[i,:size].copy_(host[position])
                started=time.monotonic_ns();calls=0;i=0
                while i<len(reserved):
                    stop=i+1
                    while stop<len(reserved) and reserved[stop][2]==reserved[i][2]+stop-i:stop+=1
                    count=os.pwritev(b.fd,[memoryview(staged[i:stop].numpy()).cast('B')],reserved[i][2]*unit)
                    if count!=(stop-i)*unit:raise IOError('Short O_DIRECT write')
                    calls+=1;i=stop
                os.fsync(b.fd)
                with b.lock:
                    for _,key,slot in reserved:b.index[key]=(slot,size)
                    b.stats['write_calls']+=calls;b.stats['physical_write_bytes']+=len(reserved)*unit
                    b.stats['write_ns']+=time.monotonic_ns()-started;b.stats['fsync_calls']+=1
                self.event('ssd_write_batch',object_kind=kind,objects=len(reserved),write_calls=calls,fsync_calls=1,
                           payload_bytes=len(reserved)*size,physical_bytes=len(reserved)*unit)
                return len(reserved)
            except BaseException:
                with b.lock:b.free_slots.extend(slot for _,_,slot in reserved)
                raise
    def submit_put(self,kind,keys,host):
        return self.write_executor.submit(self.put,kind,list(keys),host)
    def read(self,kind,keys,buffer):
        if len(keys)>self.widths[kind] or not 0<=buffer<self.depth:raise ValueError('Read batch geometry')
        if self._fault_path and os.path.isfile(self._fault_path):
            with self._fault_lock:
                self._fault_seen+=1
                if self._fault_seen>=self._fault_after and not self._fault_injected:
                    self._fault_injected=True;raise OSError('Deliberate lifecycle-audit SSD read failure')
        b=self.backends[kind];size=self.sizes[kind];unit=align(size);started=time.monotonic_ns();pinned=[]
        try:
            with b.lock:
                slots=[]
                for destination,key in enumerate(keys):
                    slot,n=b.index[key]
                    if n!=size or not self.leases.pinned(key):raise ValueError('Unleased or mismatched SSD read')
                    slots.append((slot,destination,key));self.readers[kind][key]+=1;pinned.append(key)
            slots.sort();host=self.staging[kind][buffer];calls=0;i=0;segments=[]
            while i<len(slots):
                stop=i+1
                while stop<len(slots) and slots[stop][0]==slots[i][0]+stop-i:stop+=1
                segments.append((slots[i][0]*unit,[(host.data_ptr()+d*unit,unit) for _,d,_ in slots[i:stop]]))
                calls+=1;i=stop
            use_uring=self.engine=='uring' or (self.engine=='auto' and len(segments)>1)
            if use_uring:
                from uring_io import read_batch
                try:read_batch(b.fd,segments)
                except OSError as error:
                    if self.engine!='auto' or error.errno not in (errno.ENOSYS,errno.EPERM,errno.EOPNOTSUPP):raise
                    self.event('ssd_engine_fallback',error=str(error));self.engine='preadv';use_uring=False
            if not use_uring:
                # Preserve the standard path and its real short-read checks.
                import ctypes
                for offset,targets in segments:
                    vectors=[memoryview((ctypes.c_ubyte*n).from_address(address)).cast('B') for address,n in targets]
                    count=os.preadv(b.fd,vectors,offset)
                    if count!=sum(n for _,n in targets):raise IOError('Short O_DIRECT SSD read')
            read_end=time.monotonic_ns()
            with b.lock:
                for key in keys:b.index.move_to_end(key)
                b.stats['read_calls']+=calls;b.stats['physical_read_bytes']+=len(keys)*unit;b.stats['read_ns']+=read_end-started
            result=host[:len(keys)*unit].view(len(keys),unit)[:,:size];packed=self.packed[kind][buffer]
            if packed is not None:packed[:len(keys)].copy_(result);result=packed[:len(keys)]
            self.event('ssd_read_batch',object_kind=kind,objects=len(keys),pread_calls=0 if use_uring else calls,
                       io_requests=calls,dispatch_calls=1 if use_uring else calls,engine='uring' if use_uring else 'preadv',physical_bytes=len(keys)*unit,
                       payload_bytes=len(keys)*size,start_ns=started,end_ns=read_end,pack_ns=time.monotonic_ns()-read_end,direct_io=True,buffer=buffer)
            return result
        finally:
            with b.lock:
                for key in pinned:
                    self.readers[kind][key]-=1
                    if not self.readers[kind][key]:del self.readers[kind][key]
    def submit(self,kind,keys,buffer):
        submitted=time.monotonic_ns()
        def run():
            self.event('ssd_read_start',object_kind=kind,queue_ns=time.monotonic_ns()-submitted)
            return self.read(kind,keys,buffer)
        return self.executor.submit(run)
    def close(self):
        if self.closed:return
        self.executor.shutdown(wait=True);self.write_executor.shutdown(wait=True)
        for b in self.backends.values():b.close()
        self.closed=True
