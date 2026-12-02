"""Atomic four-page objects for selected153; shared metadata is never orphaned.

Only indices are host-resident. Native SSD uses Mooncake GPU-pointer GET/PUT;
CPU offload uses the original bounded pinned arena. Read amplification and
GPU page materialization are explicitly logged, outside native GET windows.
"""
import ctypes as C
import hashlib,os,threading,time
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
import torch

CAPACITY=421760
BUNDLE=4*CAPACITY

class GroupLeases:
    def __init__(self,leases,members):self.leases=leases;self.members=members
    def pinned(self,key):return self.leases.pinned(key) or any(self.leases.pinned(k) for k in self.members.get(key,()))

def grouped_backend(Base):
 class GroupedIO:
    def __init__(self,directory,rank,sizes,leases,event,widths=None,pitched=()):
        self.lock=threading.RLock();self.alias={};self.members={};self.event=event
        self.base=Base(directory,rank,dict(sizes,kv=BUNDLE),GroupLeases(leases,self.members),event,widths,pitched)
        self.executor=self.base.executor;self.device=self.base.device
        self.backends=dict(self.base.backends)
        self.backends['kv']=SimpleNamespace(lock=self.lock,index=OrderedDict())
        self.lib=C.CDLL(str(Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])/'libstorage-group153.so'))
        self.pack=self.lib.storage_pack;self.pack.argtypes=[C.c_void_p]*3+[C.c_int,C.c_void_p];self.pack.restype=C.c_int
        self.unpack=self.lib.storage_unpack;self.unpack.argtypes=[C.c_void_p]*3+[C.c_int,C.c_int64,C.c_void_p,C.c_void_p];self.unpack.restype=C.c_int
        self.put_stream=torch.cuda.Stream();self.put_wire=torch.empty((8,BUNDLE),device='cuda',dtype=torch.uint8)
        self.base.register(self.put_wire)
        # Preallocate and charge the maximum bounded receive workspaces at bind.
        self.banks=[];self.local=threading.local();self.bank_lock=threading.Lock()
        for _ in range(int(os.environ.get('KVSERVE_NATIVE_READERS','4'))):
            wire=torch.empty((32,BUNDLE),device='cuda',dtype=torch.uint8)
            self.base.register(wire);self.banks.append((wire,torch.cuda.Stream(),torch.zeros(1,dtype=torch.int32,device='cuda')))
        self.next_bank=0;self.closed=False
        event('selected153_storage_bound',format='selected153-group4-v1',shared_k_metadata=True,
              persistent_payload_padding=0,receive_scratch_bytes=sum(x[0].nbytes for x in self.banks))
    def __getattr__(self,name):return getattr(self.base,name)
    def register(self,tensor):self.base.register(tensor)
    def _prune_cpu(self):
        if not hasattr(self.base,'arena'):return
        alive=set(self.base.arena.entries)
        for physical in list(self.members):
            if physical not in alive:
                for key in self.members.pop(physical):
                    if key in self.alias and self.alias[key][0]==physical:
                        self.alias.pop(key,None);self.backends['kv'].index.pop(key,None)
    def exists(self,kind,keys):
        if kind!='kv':return self.base.exists(kind,keys)
        with self.lock:
            aliases=[self.alias.get(k) for k in keys]
        physical=list(dict.fromkeys(a[0] for a in aliases if a))
        found=dict(zip(physical,self.base.exists('kv',physical)))
        return [int(bool(a and found.get(a[0])==1)) for a in aliases]
    def put_gpu(self,kind,keys,wire,lengths=None):
        if kind!='kv':return self.base.put_gpu(kind,keys,wire,lengths)
        if not (0<len(keys)<=32 and len(set(keys))==len(keys) and lengths and len(lengths)==len(keys)):
            raise ValueError('Selected153 grouped PUT geometry')
        if wire.shape[1]!=CAPACITY or any(not 15864<=n<=CAPACITY-12288 for n in lengths):
            raise ValueError('Selected153 page envelope capacity')
        # NativeL3Linker fences the codec producer stream before PUT, matching
        # NativeMooncakeIO's contract. Do not add a device-wide model barrier.
        physical=[];sizes=[];descriptors=[];updates={};members={}
        with self.lock:
            self._prune_cpu()
            for first in range(0,len(keys),4):
                batch=keys[first:first+4];ls=lengths[first:first+4]
                identity=hashlib.sha256(('\0'.join(batch)+'\0'+repr(ls)).encode()).hexdigest()
                key=f'selected153-group4-r{self.base.rank}-{identity}'
                bundle=len(physical);offset=0
                for j,(logical,n) in enumerate(zip(batch,ls)):
                    descriptors.append(((first+j)*CAPACITY,bundle*BUNDLE+offset,n))
                    updates[logical]=(key,offset,n,tuple(ls));offset+=n
                physical.append(key);sizes.append(offset);members[key]=tuple(batch)
            with torch.cuda.stream(self.put_stream):
                desc=torch.tensor(descriptors,dtype=torch.int64,device='cuda')
                rc=self.pack(wire.data_ptr(),self.put_wire.data_ptr(),desc.data_ptr(),len(descriptors),self.put_stream.cuda_stream)
                if rc:raise RuntimeError(('storage_pack',rc))
            self.put_stream.synchronize()
            self.members.update(members)
            try:self.base.put_gpu('kv',physical,self.put_wire,sizes)
            except BaseException:
                for k in members:
                    if k not in self.base.backends['kv'].index:self.members.pop(k,None)
                raise
            self.alias.update(updates)
            for k,a in updates.items():self.backends['kv'].index[k]=(0,a[2])
            self._prune_cpu()
        self.event('selected153_group_put',logical_pages=len(keys),physical_objects=len(physical),payload_bytes=sum(sizes))
        return len(keys)
    def _bank(self):
        if not hasattr(self.local,'bank'):
            with self.bank_lock:
                if self.next_bank>=len(self.banks):raise RuntimeError('Unbounded grouped receive workers')
                self.local.bank=self.banks[self.next_bank];self.next_bank+=1
        return self.local.bank
    def read_gpu(self,kind,keys,wire):
        if kind!='kv':return self.base.read_gpu(kind,keys,wire)
        torch.cuda.set_device(self.device)
        if not 0<len(keys)<=32 or wire.shape[1]!=CAPACITY:raise ValueError('Grouped GET geometry')
        with self.lock:aliases=[self.alias[k] for k in keys]
        physical=list(dict.fromkeys(a[0] for a in aliases));slots={k:i for i,k in enumerate(physical)}
        scratch,stream,error=self._bank()
        self.base.read_gpu('kv',physical,scratch)
        start=time.monotonic_ns()
        descs=[(slots[a[0]]*BUNDLE+a[1],a[2],slots[a[0]]*BUNDLE,i) for i,a in enumerate(aliases)]
        with torch.cuda.stream(stream):
            error.zero_()
            desc=torch.tensor(descs,dtype=torch.int64,device='cuda')
            rc=self.unpack(scratch.data_ptr(),wire.data_ptr(),desc.data_ptr(),len(descs),CAPACITY,error.data_ptr(),stream.cuda_stream)
            if rc:raise RuntimeError(('storage_unpack',rc))
        stream.synchronize()
        if error.item():raise RuntimeError('Invalid selected153 grouped storage packet')
        physical_bytes=sum(sum(next(a[3] for a in aliases if a[0]==k)) for k in physical)
        self.event('selected153_materialize',logical_pages=len(keys),physical_objects=len(physical),
                   requested_bytes=sum(a[2] for a in aliases),read_bytes=physical_bytes,
                   start_ns=start,end_ns=time.monotonic_ns())
        return wire
    def close(self):
        if self.closed:return
        self.closed=True;self.base.close();self.put_stream.synchronize()
        for _,stream,_ in self.banks:stream.synchronize()
 return GroupedIO
