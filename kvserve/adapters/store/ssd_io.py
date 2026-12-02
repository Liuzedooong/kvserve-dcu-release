"""Pinned, bounded O_DIRECT read pipeline over the pinned upstream SSD backend."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import os
import time
import torch
import threading
from original_ssd_backend import DirectSSDBackend, align


class NoRemoteStore:
    def close(self):
        pass


class SSDIO:
    def __init__(self, directory, rank, sizes, leases, event):
        self.event = event
        self.leases = leases
        self.backends = {}
        self.sizes = sizes
        # Optional fault injection is enabled only in a separate lifecycle audit server.
        self._fault_path=os.environ.get('KVSERVE_AUDIT_FAULT_PATH')
        self._fault_after=int(os.environ.get('KVSERVE_AUDIT_FAIL_READ_NUMBER','3'))
        self._fault_seen=0;self._fault_injected=False;self._fault_lock=threading.Lock()
        for kind in ('kv','state'):
            root=Path(directory)/f'rank{rank}'/kind
            root.mkdir(parents=True,exist_ok=False)
            capacity=(16 if kind=='kv' else 8)<<30
            backend=DirectSSDBackend(NoRemoteStore(),str(root),capacity)
            self.backends[kind]=backend
            assert os.O_DIRECT & __import__('fcntl').fcntl(backend.fd,__import__('fcntl').F_GETFL)
        self.executor=ThreadPoolExecutor(max_workers=2,thread_name_prefix='q38-ssd-pread')
        capacity=max(8*align(sizes['kv']),align(sizes['state']))
        self.backing=[]
        self.host=[]
        for _ in range(2):
            base=torch.empty(capacity+4096,dtype=torch.uint8,pin_memory=True)
            start=(-base.data_ptr())%4096
            host=base[start:start+capacity]
            assert host.data_ptr()%4096==0 and host.is_pinned()
            self.backing.append(base)
            self.host.append(host)
        self.pack_batches=os.environ.get('KVSERVE_PINNED_PACK','1')=='1'
        self.packed={k:[torch.empty((8,size),dtype=torch.uint8,pin_memory=True) for _ in range(2)]
            for k,size in sizes.items() if self.pack_batches and k=='kv' and size%4096}
        self.event('ssd_backend_ready',packed_pinned_bytes=sum(t.nbytes for pair in self.packed.values() for t in pair),direct_io=True,no_memory_owner=True,
            staging_buffers=2,staging_bytes=capacity*2,async_read=True,
            files={k:str(v.path) for k,v in self.backends.items()})

    def exists(self,kind,keys):
        return self.backends[kind].batch_is_exist(keys)

    def put(self,kind,keys,host):
        backend=self.backends[kind]
        size=self.sizes[kind]
        saved=0
        with backend.lock:
            for i,key in enumerate(keys):
                if key in backend.index:
                    backend.index.move_to_end(key)
                    continue
                unit=align(size)
                if backend.slot_bytes is None:backend.slot_bytes=unit
                assert backend.slot_bytes==unit
                if (backend.next_slot+1)*unit>backend.max_bytes and not backend.free_slots:
                    victim=next((k for k in backend.index if not self.leases.pinned(k)),None)
                    if victim is None:raise RuntimeError('SSD capacity has no unleased LRU victim')
                    slot,_=backend.index.pop(victim)
                    backend.free_slots.append(slot)
                    backend.stats['evictions']+=1
                slot,new=backend._slot_for_write(key,size)
                assert new
                backend._physical_write(slot,memoryview(host[i,:size].numpy()))
                backend.index[key]=(slot,size)
                saved+=1
            if keys:os.fsync(backend.fd)
        self.event('ssd_write_batch',object_kind=kind,objects=len(keys),saved=saved,
                   physical_written=backend.stats['physical_write_bytes'],direct_io=True)
        return saved

    def read(self,kind,keys,buffer):
        if self._fault_path and os.path.isfile(self._fault_path):
            with self._fault_lock:
                self._fault_seen+=1
                if self._fault_seen>=self._fault_after and not self._fault_injected:
                    self._fault_injected=True
                    self.event('audit_injected_io_error',object_kind=kind,after_read_batches=self._fault_seen)
                    raise OSError('Deliberate lifecycle-audit SSD read failure')
        backend=self.backends[kind]
        unit=align(self.sizes[kind]);size=self.sizes[kind]
        if kind=='state' and len(keys)!=1:raise ValueError('Exactly one checkpoint per read batch')
        started=time.monotonic_ns()
        calls=0
        with backend.lock:
            slots=[]
            for key in keys:
                slot,n=backend.index[key]
                assert n==size and self.leases.pinned(key)
                slots.append(slot)
            i=0
            while i<len(slots):
                stop=i+1
                while stop<len(slots) and slots[stop]==slots[i]+stop-i:stop+=1
                target=memoryview(self.host[buffer][i*unit:stop*unit].numpy())
                count=os.preadv(backend.fd,[target],slots[i]*unit)
                if count!=(stop-i)*unit:raise IOError('Short O_DIRECT SSD read')
                calls+=1;i=stop
            for key in keys:backend.index.move_to_end(key)
            elapsed=time.monotonic_ns()-started
            backend.stats['read_calls']+=calls
            backend.stats['physical_read_bytes']+=len(keys)*unit
            backend.stats['read_ns']+=elapsed
        read_end=time.monotonic_ns()
        result=self.host[buffer][:len(keys)*unit].view(len(keys),unit)[:,:size]
        pack_started=time.monotonic_ns()
        packed=getattr(self,'pack_batches',True) and not result.is_contiguous()
        if packed:
            target=self.packed[kind][buffer][:len(keys)]
            target.copy_(result)
            result=target
        if getattr(self,'pack_batches',True) and not result.is_contiguous():
            raise RuntimeError('SSD batch must be contiguous before H2D')
        self.event('ssd_read_batch',object_kind=kind,objects=len(keys),pread_calls=calls,
            physical_bytes=len(keys)*unit,payload_bytes=len(keys)*size,
            start_ns=started,end_ns=read_end,direct_io=True,buffer=buffer,
            packed_pinned=packed,pack_ns=time.monotonic_ns()-pack_started)
        return result

    def submit(self,kind,keys,buffer):
        return self.executor.submit(self.read,kind,list(keys),buffer)

    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)
        for kind,backend in self.backends.items():
            self.event('ssd_close',object_kind=kind,**backend.stats)
            backend.close()

