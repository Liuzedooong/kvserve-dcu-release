"""Native Mooncake local-disk storage. Indices contain metadata, never payloads.

The direct-linker owns GPU wire buffers. Mooncake owns the disk implementation;
this module does not implement preadv, filesystem payload I/O, or a host L2.
"""
import os,time,threading
from pathlib import Path
from collections import OrderedDict
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import torch
from mooncake.store import MooncakeDistributedStore,ReplicateConfig,ObjectDataType

class NativeMooncakeIO:
    def __init__(self,directory,rank,sizes,leases,event,widths=None,pitched=()):
        self.rank=rank;self.sizes=sizes;self.event=event;self.leases=leases
        self.backends={n:SimpleNamespace(lock=threading.RLock(),index=OrderedDict()) for n in sizes}
        readers=int(os.environ.get('KVSERVE_NATIVE_READERS','2'))
        if readers not in (2,4,8):raise ValueError('Unsupported native SSD reader count')
        self.executor=ThreadPoolExecutor(max_workers=readers,thread_name_prefix='mooncake-native-get')
        self.registered={};self.closed=False;self.sealed=set();self.device=torch.cuda.current_device()
        base=int(os.environ.get('KVSERVE_MC_OWNER_BASE','28152'))
        self.owner=os.environ['KVSERVE_MC_HOST']+':'+str(base+rank)
        self.memory_segments=os.environ['KVSERVE_MC_SEGMENTS'].split(',')
        world=torch.distributed.get_world_size()
        hcas=os.environ.get('KVSERVE_MC_HCAS',','.join(['shca_2']*world)).split(',')
        if len(self.memory_segments)!=world or len(hcas)!=world or self.owner!=self.memory_segments[rank]:
            raise ValueError(('Store owner topology',self.owner,self.memory_segments,hcas))
        self.root=Path(directory)/('mooncake-rank'+str(rank));self.root.mkdir(parents=True,exist_ok=False)
        self.store=MooncakeDistributedStore()
        rc=self.store.setup(dict(local_hostname=self.owner,metadata_server='http://'+os.environ['KVSERVE_MC_MASTER_HOST']+':28195/metadata',
            master_server_addr=os.environ['KVSERVE_MC_MASTER_HOST']+':28156',global_segment_size=8<<30,local_buffer_size=32<<20,
            protocol='rdma',rdma_devices=hcas[rank],enable_ssd_offload=True,ssd_offload_path=str(self.root)))
        if rc!=0:raise RuntimeError(('Mooncake setup',rc))
        self.config=ReplicateConfig();self.config.data_type=ObjectDataType.KVCACHE
        self.config.preferred_segment=self.owner
        self.event('native_mooncake_ready',protocol='rdma',local_ssd=True,no_l2=True,
            memory_segment_bytes=8<<30,storage_path=str(self.root),owner=self.owner,rdma_device=hcas[rank],memory_replicas_cleared_before_measurement=True)

    def register(self,tensor):
        storage=tensor.untyped_storage();ptr=int(storage.data_ptr());n=int(storage.nbytes())
        if ptr not in self.registered:
            rc=self.store.register_buffer(ptr,n)
            if rc not in (0,None):raise RuntimeError(('Mooncake GPU registration',rc))
            self.registered[ptr]=tensor

    def exists(self,kind,keys):
        if not keys:return []
        return self.store.batch_is_exist(keys)

    def put_gpu(self,kind,keys,wire,lengths=None):
        self.register(wire);size=self.sizes[kind];assert wire.shape[1]==size
        start=time.monotonic_ns()
        lengths=lengths if lengths is not None else [size]*len(keys)
        assert len(lengths)==len(keys) and all(0<n<=size for n in lengths)
        result=self.store.batch_put_from(keys,[wire[i].data_ptr() for i in range(len(keys))],lengths,self.config)
        if result!=[0]*len(keys):raise RuntimeError(('Mooncake native put',result))
        b=self.backends[kind]
        with b.lock:
            for key,n in zip(keys,lengths):b.index[key]=(0,n);self.sealed.discard(key)
        self.event('native_l3_put',object_kind=kind,objects=len(keys),payload_bytes=sum(lengths),
            start_ns=start,end_ns=time.monotonic_ns(),source_device='cuda')
        return len(keys)

    def read_gpu(self,kind,keys,wire):
        torch.cuda.set_device(self.device);self.register(wire);size=self.sizes[kind]
        # Measured reads are permitted only after the disk-only barrier verified
        # every key. Warmup may use memory replicas and is logged separately.
        start=time.monotonic_ns()
        b=self.backends[kind]
        with b.lock:lengths=[b.index[k][1] for k in keys]
        result=self.store.batch_get_into(keys,[wire[i].data_ptr() for i in range(len(keys))],lengths)
        if result!=lengths:raise RuntimeError(('Mooncake native get',kind,result))
        end=time.monotonic_ns()
        self.event('native_l3_read',object_kind=kind,objects=len(keys),payload_bytes=sum(lengths),
            start_ns=start,end_ns=end,destination_device='cuda',disk_only_keys=sum(k in self.sealed for k in keys))
        return wire

    def seal_disk(self):
        keys=[k for b in self.backends.values() for k in b.index if k not in self.sealed]
        if not keys:return
        started=time.monotonic();pending=set(keys);deadline=started+180
        while pending:
            for first in range(0,len(keys),256):
                batch=[k for k in keys[first:first+256] if k in pending]
                if not batch:continue
                desc=self.store.batch_get_replica_desc(batch)
                for k,reps in desc.items():
                    if any(x.is_local_disk_replica() and str(x.status).endswith('COMPLETE') for x in reps):pending.discard(k)
            if not pending:break
            if time.monotonic()>deadline:raise RuntimeError(('SSD persist timeout',len(pending),len(keys)))
            time.sleep(.25)
        # Native descriptors renew leases. Let the explicitly configured 1 ms
        # lease expire before removing this writer's memory replicas.
        time.sleep(.1)
        for first in range(0,len(keys),256):
            batch=keys[first:first+256]
            # A TP writer can allocate its object on either native memory
            # owner. Clear both segments, using the object's owning client.
            for segment in self.memory_segments:self.store.batch_replica_clear(batch,segment)
            desc=self.store.batch_get_replica_desc(batch)
            invalid=[k for k in batch if k not in desc or not any(x.is_local_disk_replica() for x in desc[k]) or any(x.is_memory_replica() for x in desc[k])]
            if invalid:
                # Older Mooncake packages may retain a longer default lease.
                time.sleep(12)
                for segment in self.memory_segments:self.store.batch_replica_clear(invalid,segment)
                check=self.store.batch_get_replica_desc(invalid)
                if any(k not in check or any(x.is_memory_replica() for x in check[k]) or not any(x.is_local_disk_replica() for x in check[k]) for k in invalid):
                    raise RuntimeError(('Memory replica remained before SSD measurement',invalid[:2]))
            self.sealed.update(batch)
        fd_flags=[]
        for fd in Path('/proc/self/fd').iterdir():
            try:
                target=os.readlink(fd)
                if str(self.root) not in target:continue
                info=Path('/proc/self/fdinfo',fd.name).read_text()
                flags=int(next(line.split()[1] for line in info.splitlines() if line.startswith('flags:')),8)
                fd_flags.append(dict(path=target,flags=flags,direct=bool(flags&os.O_DIRECT)))
            except (OSError,StopIteration):pass
        self.event('native_disk_barrier',keys=len(keys),sealed_total=len(self.sealed),elapsed_s=time.monotonic()-started,
            memory_replicas=0,local_disk_replicas=len(keys),open_storage_fds=fd_flags)

    def close(self):
        if self.closed:return
        self.closed=True;self.executor.shutdown(wait=True)
        for ptr in self.registered:self.store.unregister_buffer(ptr)
        self.store.close();self.registered.clear()
