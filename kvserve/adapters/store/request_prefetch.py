"""Request-owned bounded transport staging, not a reusable host history cache."""
from dataclasses import dataclass,field
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import threading
import time
import os
from original_ssd_backend import align
from ssd_pipeline import aligned_pinned
from ssd_ranges import read_registered
from async_events import bind_io_thread

@dataclass
class Ticket:
    rid:str
    generation:int
    groups:dict
    bytes:int
    lease:tuple
    state:str='queued'
    cancel:object=field(default_factory=threading.Event)
    future:object=None
    storage:dict=field(default_factory=dict)
    backing:list=field(default_factory=list)
    started:int=0
    ready:int=0
    released:bool=False
    offset:object=None
    held:bool=False

class RequestPrefetch:
    def __init__(self,io,leases,event,max_requests=16,max_bytes=2<<30):
        if not 1<=max_requests<=64 or not 4096<=max_bytes<=16<<30 or max_bytes%4096:
            raise ValueError('Invalid bounded prefetch capacity')
        self.io=io;self.leases=leases;self.event=event;self.max_requests=max_requests;self.max_bytes=max_bytes
        self.max_request_bytes=int(os.environ.get('KVSERVE_PREFETCH_MAX_REQUEST_BYTES',str(48<<20)))
        if not 4096<=self.max_request_bytes<=16<<30:raise ValueError('Invalid per-request prefetch bound')
        self.lock=threading.RLock();self.tickets={};self.reserved=0;self.generation=0;self.closed=False
        self.changed=threading.Condition(self.lock);self.active=0;self.free=[(0,max_bytes)]
        self.base,self.slab=aligned_pinned(max_bytes)
        self.kv_width=int(os.environ.get('KVSERVE_PREFETCH_KV_WIDTH','128'))
        if self.kv_width not in (32,64,128):raise ValueError('Invalid prefetch read width')
        self.worker=ThreadPoolExecutor(max_workers=2,initializer=bind_io_thread,thread_name_prefix='kv-next-prefetch')

    def submit(self,rid,groups):
        groups={n:tuple(keys) for n,keys in groups.items() if keys}
        size=sum(len(keys)*align(self.io.sizes[n]) for n,keys in groups.items())
        with self.lock:
            if self.closed or rid in self.tickets or len(self.tickets)>=64 or size>self.max_bytes:return False
            if size>self.max_request_bytes:
                self.event('request_prefetch_bypassed',rid=rid,bytes=size,limit=self.max_request_bytes,reason='request_size')
                return False
            if not groups:return False
            # Queued metadata does not pin old history. The worker revalidates under
            # storage locks when it has obtained a bounded transport-slab region.
            with ExitStack() as stack:
                for n in sorted(groups):stack.enter_context(self.io.backends[n].lock)
                if any(k not in self.io.backends[n].index for n,keys in groups.items() for k in keys):return False
                self.generation+=1;lease=('prefetch',rid,self.generation)
            t=Ticket(rid,self.generation,groups,size,lease);self.tickets[rid]=t
            try:t.future=self.worker.submit(self._fill,t)
            except BaseException:self._release(t);raise
            return True

    def _fill(self,t):
        t.started=time.monotonic_ns()
        try:
            with self.changed:
                t.state='preparing'
                while True:
                    if self.closed or t.cancel.is_set():t.state='cancelled';return
                    at=next((i for i,(_,size) in enumerate(self.free) if size>=t.bytes),None)
                    if at is not None and self.active<self.max_requests:
                        offset,size=self.free.pop(at)
                        if size>t.bytes:self.free.insert(at,(offset+t.bytes,size-t.bytes))
                        t.offset=offset;t.held=True;self.reserved+=t.bytes;self.active+=1;break
                    self.changed.wait(.05)
                with ExitStack() as stack:
                    for n in sorted(t.groups):stack.enter_context(self.io.backends[n].lock)
                    if any(k not in self.io.backends[n].index for n,keys in t.groups.items() for k in keys):raise KeyError('Queued prefix evicted before prefetch')
                    self.leases.replace(t.lease,[k for keys in t.groups.values() for k in keys])
                t.state='reading'
            position=t.offset
            for name,keys in t.groups.items():
                if t.cancel.is_set():break
                unit=align(self.io.sizes[name]);n=len(keys)*unit
                t.storage[name]=self.slab[position:position+n].view(len(keys),unit);position+=n
                width=self.kv_width if name=='kv' else 4
                for first in range(0,len(keys),width):
                    if t.cancel.is_set():break
                    read_registered(self.io,name,keys[first:first+width],t.storage[name][first:first+width])
            with self.lock:
                if t.cancel.is_set():t.state='cancelled'
                else:t.state='dfs_prefetched';t.ready=time.monotonic_ns()
            self.event('request_prefetch_ready',rid=t.rid,generation=t.generation,state=t.state,
                       bytes=t.bytes,elapsed_ns=time.monotonic_ns()-t.started)
        except BaseException as error:
            with self.lock:t.state='failed'
            self.event('request_prefetch_failed',rid=t.rid,error=str(error),generation=t.generation)

    def status(self,rid):
        with self.lock:
            t=self.tickets.get(rid);return t.state if t else None

    def valid(self,rid):
        with self.lock:
            t=self.tickets.get(rid)
            if not t or t.state not in ('dfs_prefetched','claimed'):return False
            with ExitStack() as stack:
                for n in sorted(t.groups):stack.enter_context(self.io.backends[n].lock)
                return all(k in self.io.backends[n].index for n,keys in t.groups.items() for k in keys)

    def claim(self,rid):
        with self.lock:
            t=self.tickets.get(rid)
            if not t or t.state!='dfs_prefetched' or not self.valid(rid):return False
            t.state='claimed';return True

    def collect(self,rids):
        result={}
        with self.lock:
            for rid in rids:
                t=self.tickets.get(rid)
                if t and t.state=='claimed':
                    for n,keys in t.groups.items():
                        for i,key in enumerate(keys):result.setdefault((n,key),t.storage[n][i,:self.io.sizes[n]])
        return result

    def _release(self,t):
        if t.released:return
        t.released=True
        if self.tickets.get(t.rid) is t:del self.tickets[t.rid]
        if t.held:
            self.reserved-=t.bytes;self.active-=1;self.free.append((t.offset,t.bytes))
            merged=[]
            for off,n in sorted(self.free):
                if merged and merged[-1][0]+merged[-1][1]==off:
                    previous,size=merged.pop();merged.append((previous,size+n))
                else:merged.append((off,n))
            self.free=merged
        self.leases.release(t.lease);t.storage.clear();t.backing.clear();self.changed.notify_all()

    def cancel_ticket(self,rid):
        with self.lock:
            t=self.tickets.get(rid)
            if t is None:return
            t.cancel.set();future=t.future;self.changed.notify_all()
        try:
            if future is not None and not future.cancel():future.result()
        finally:
            with self.lock:self._release(t)

    def finish(self,rids):
        # Caller has fenced H2D and target writes before returning staging capacity.
        for rid in rids:self.cancel_ticket(rid)

    def close(self):
        with self.lock:self.closed=True;rids=list(self.tickets)
        for rid in rids:self.cancel_ticket(rid)
        self.worker.shutdown(wait=True)
