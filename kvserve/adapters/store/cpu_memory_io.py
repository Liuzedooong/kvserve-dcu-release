"""Bounded rank-local CPU KV cache; no SSD, network or Mooncake payload I/O."""
import os,time,threading
from collections import OrderedDict
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
import torch
from hbm_arena import UnifiedHBMPool
class CPUMemoryIO:
 def __init__(self,directory,rank,sizes,leases,event,widths=None,pitched=()):
  self.rank=rank;self.sizes=sizes;self.event=event;self.device=torch.cuda.current_device();self.closed=False
  size=int(float(os.environ['KVSERVE_CPU_CACHE_GIB'])*2**30)
  self.arena=UnifiedHBMPool(size,'cpu',pin_memory=True);self.arena.leases=leases;self.leases=leases
  self.backends={n:SimpleNamespace(lock=self.arena.lock,index=OrderedDict()) for n in sizes}
  self.executor=ThreadPoolExecutor(max_workers=2,thread_name_prefix='cpu-kv-restore')
  self.put_stream=torch.cuda.Stream();self.read_streams={};self.stream_lock=threading.Lock()
  self.event('cpu_cache_bound',rank_local=True,capacity_bytes=size,pinned=True,ssd_enabled=False,network_enabled=False)
 def register(self,tensor):pass
 def exists(self,kind,keys):return [int(v) for v in self.arena.exists(keys)]
 def _sync_index(self):
  for b in self.backends.values():
   for key in list(b.index):
    if key not in self.arena.entries:del b.index[key]
 def put_gpu(self,kind,keys,wire,lengths=None):
  start=time.monotonic_ns();lengths=lengths or [self.sizes[kind]]*len(keys)
  # Respect encoders' explicitly owned streams before copying their output.
  torch.cuda.synchronize(self.device)
  copied=[]
  with self.arena.lock:
   try:
    for i,(key,n) in enumerate(zip(keys,lengths)):
     if key in self.arena.entries:continue
     reserve=self.arena.reserve_many([key],n);off,_,_=reserve[key]
     try:
      with torch.cuda.stream(self.put_stream):self.arena.buffer[off:off+n].copy_(wire[i,:n],non_blocking=True)
      copied.append((key,n,reserve))
     except BaseException:self.arena.rollback(reserve);raise
    self.put_stream.synchronize()
    for key,n,reserve in copied:self.arena.publish(reserve);self.backends[kind].index[key]=(0,n)
    self._sync_index()
   except BaseException:
    self.put_stream.synchronize()
    for _,_,reserve in copied:self.arena.rollback(reserve)
    raise
   resident=self.arena.buffer.numel()-self.arena.total_free
  self.event('cpu_cache_put',object_kind=kind,objects=len(keys),payload_bytes=sum(lengths),resident_bytes=resident,evictions=self.arena.evictions,start_ns=start,end_ns=time.monotonic_ns())
  return len(keys)
 def read_gpu(self,kind,keys,wire):
  torch.cuda.set_device(self.device);start=time.monotonic_ns()
  ident=threading.get_ident()
  with self.stream_lock:
   if ident not in self.read_streams:self.read_streams[ident]=torch.cuda.Stream()
   stream=self.read_streams[ident]
  with self.arena.lock:
   entries=self.arena.snapshot(keys)
   with torch.cuda.stream(stream):
    for i,(off,_,n) in enumerate(entries):wire[i,:n].copy_(self.arena.buffer[off:off+n],non_blocking=True)
   stream.synchronize()
  self.event('cpu_cache_read',object_kind=kind,objects=len(keys),payload_bytes=sum(v[2] for v in entries),source_device='cpu',destination_device='cuda',start_ns=start,end_ns=time.monotonic_ns())
  return wire
 def seal_disk(self):raise RuntimeError('CPU cache experiment cannot use SSD barrier')
 def close(self):
  if self.closed:return
  self.closed=True;self.executor.shutdown(wait=True);self.put_stream.synchronize()
  for s in self.read_streams.values():s.synchronize()
