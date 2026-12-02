"""Reuse encoded immutable prefix frames within one completed Prefill batch.

Never cache GDN, mutable tail pages, or across batch generations. Physical page
tuples must match. Active requests retain their shared radix-prefix ownership;
cache entries own independent compressed GPU storage, not source page pointers.
"""
import copy,logging,os,threading,time
import torch
log=logging.getLogger(__name__)
LIMIT=128<<20

def register_batch(self,requests):
 if os.environ.get('KVSERVE_PD_EARLY_PREFIX')=='1':raise RuntimeError('Prefix reuse requires completed Prefill')
 if not hasattr(self,'reuse_lock'):
  self.reuse_lock=threading.Lock();self.reuse_rooms={};self.reuse_epoch=0
  self.reuse_current=None;self.reuse_cache={};self.reuse_cache_epoch=None;self.reuse_bytes=0
 with self.reuse_lock:
  self.reuse_epoch+=1;epoch=self.reuse_epoch
  # A request's pinned prefix is read-only. Exclude the incomplete 256-token
  # quantization/QSA group. Later writes belong to the excluded tail.
  for req in requests:
   if req.bootstrap_room is not None and len(requests)>1:
    safe=max(0,len(req.prefix_indices)-int(getattr(req,'host_hit_length',0)))//256*4
    self.reuse_rooms[req.bootstrap_room]=(epoch,safe)
  while len(self.reuse_rooms)>4096:
   self.reuse_rooms.pop(next(iter(self.reuse_rooms))) # Safe fallback to encoding.

def install(cls):
 if getattr(cls,'prefix_reuse_installed',False):return
 original=cls.encode
 cls.register_reuse_batch=register_batch
 def encode(self,indices,tokens,trace,room,wire=None):
  if not hasattr(self,'reuse_lock'):return original(self,indices,tokens,trace,room,wire)
  frame=self.runtime.wire if wire is None else wire
  rows=indices.tolist() if hasattr(indices,'tolist') else list(indices)
  if tokens!=len(rows)*64 or not 0<len(rows)<=self.max_pages:raise ValueError('Prefix reuse frame bounds')
  with self.reuse_lock:
   if self.reuse_current is None or self.reuse_current[0]!=room:
    context=self.reuse_rooms.pop(room,None)
    self.reuse_current=[room,context,0]
   _,context,offset=self.reuse_current
   self.reuse_current[2]+=len(rows)
  if context is None or offset+len(rows)>context[1]:return original(self,rows,tokens,trace,room,wire)
  epoch=context[0]
  if self.reuse_cache_epoch!=epoch:
   self.reuse_cache.clear();self.reuse_bytes=0;self.reuse_cache_epoch=epoch
  key=tuple(rows);cached=self.reuse_cache.get(key)
  verify=os.environ.get('KVSERVE_PD_REUSE_VERIFY')=='1'
  start=time.perf_counter_ns()
  if cached is not None and not verify:
   saved,size,extra=cached
   frame[:size].copy_(saved);self.runtime.stream.synchronize()
   meta=copy.deepcopy(extra)
   if trace:
    import hashlib
    meta[3]=hashlib.sha256(frame[:size].cpu().numpy()).hexdigest()
   else:meta[3]=None
   log.info('QWEN_REUSE_HIT room=%d pages=%d epoch=%d verified=0',room,len(rows),epoch)
   log.info('QWEN_PACKET127_SEND room=%d pages=%d tokens=%d main_raw=%d qsa_raw=%d wire=%d pack_ms=%.3f',room,len(rows),tokens,len(rows)*393216,len(rows)*49152,size,(time.perf_counter_ns()-start)/1e6)
   return size,True,meta
  result=original(self,rows,tokens,trace,room,wire)
  size,compressed,extra=result
  if cached is not None:
   saved,expected_size,expected_extra=cached
   if size!=expected_size or extra[:3]!=expected_extra[:3] or not torch.equal(frame[:size],saved):raise RuntimeError('Immutable prefix encoded bytes changed within batch')
   log.info('QWEN_REUSE_HIT room=%d pages=%d epoch=%d verified=1',room,len(rows),epoch)
  elif compressed and self.reuse_bytes+size<=LIMIT:
   saved=frame[:size].clone();self.runtime.stream.synchronize()
   self.reuse_cache[key]=(saved,size,copy.deepcopy(extra));self.reuse_bytes+=size
   log.info('QWEN_REUSE_STORE room=%d pages=%d epoch=%d bytes=%d',room,len(rows),epoch,size)
  return result
 cls.encode=encode;cls.prefix_reuse_installed=True
