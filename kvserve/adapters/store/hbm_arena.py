"""Same-budget LRU arena with indexed free extents and transactional reservations."""
from bisect import bisect_left,insort
from collections import OrderedDict
import threading
import torch
from safe_leases import RequestLeases

class UnifiedHBMPool:
    def __init__(self,size,device,pin_memory=False):
        self.buffer=torch.empty(size,dtype=torch.uint8,device=device,pin_memory=pin_memory)
        self.entries=OrderedDict();self.leases=RequestLeases();self.evictions=0
        self.lock=threading.RLock();self.reservations={};self.free_by_offset={0:size}
        self.offsets=[0];self.by_size=[(size,0)];self.total_free=size
    def _remove(self,start):
        count=self.free_by_offset.pop(start)
        at=bisect_left(self.offsets,start);self.offsets.pop(at)
        at=bisect_left(self.by_size,(count,start));self.by_size.pop(at)
        self.total_free-=count
        return count
    def _insert(self,start,count):
        if count<=0:return
        self.free_by_offset[start]=count;insort(self.offsets,start);insort(self.by_size,(count,start));self.total_free+=count
    def release(self,offset,size):
        with self.lock:
            if offset<0 or size<=0 or offset%4096 or size%4096 or offset+size>self.buffer.numel():raise ValueError('Invalid free extent')
            at=bisect_left(self.offsets,offset)
            if ((at and self.offsets[at-1]+self.free_by_offset[self.offsets[at-1]]>offset)
                    or (at<len(self.offsets) and offset+size>self.offsets[at])):raise ValueError('Overlapping free extent')
            if at and self.offsets[at-1]+self.free_by_offset[self.offsets[at-1]]==offset:
                previous=self.offsets[at-1];size+=self._remove(previous);offset=previous;at-=1
            if at<len(self.offsets) and offset+size==self.offsets[at]:size+=self._remove(self.offsets[at])
            self._insert(offset,size)
    def _allocate(self,size):
        aligned=(size+4095)//4096*4096
        if aligned<=0 or aligned>self.buffer.numel():raise ValueError('Invalid HBM object size')
        while True:
            at=bisect_left(self.by_size,(aligned,-1))
            if at<len(self.by_size):
                count,offset=self.by_size[at];self._remove(offset);self._insert(offset+aligned,count-aligned)
                return offset,aligned
            victim=next((k for k in self.entries if not self.leases.pinned(k)),None)
            if victim is None:raise RuntimeError('All HBM entries leased; no legal LRU victim')
            offset,count,_=self.entries.pop(victim);self.release(offset,count);self.evictions+=1
    def allocate(self,key,size):
        with self.lock:return self._allocate(size)
    def reserve_many(self,keys,size):
        if len(set(keys))!=len(keys):raise ValueError('Duplicate HBM reservation')
        aligned=(size+4095)//4096*4096
        if size<=0 or aligned>self.buffer.numel():raise ValueError('Invalid HBM reservation size')
        if len(keys)*aligned>self.buffer.numel():raise ValueError('HBM batch exceeds total arena capacity')
        acquired={}
        with self.lock:
            if any(k in self.entries or k in self.reservations for k in keys):raise ValueError('HBM key already exists')
            # Most full-pool batches need several objects. Select that LRU prefix once,
            # instead of re-scanning the same leased prefix for each new object.
            shortage=len(keys)*aligned-self.total_free
            victims=[];released=0
            if shortage>0:
                for key,value in self.entries.items():
                    if not self.leases.pinned(key):
                        victims.append(key);released+=value[1]
                        if released>=shortage:break
                if released<shortage:raise RuntimeError('Insufficient unleased HBM for batch reservation')
                for key in victims:
                    off,count,_=self.entries.pop(key);self.release(off,count);self.evictions+=1
            # Byte capacity alone isn't sufficient for mixed-size fragmented extents.
            # Ensure enough aligned units BEFORE reserving any of the batch's objects.
            if sum(count//aligned for count,_ in self.by_size)<len(keys):
                for key in list(self.entries):
                    if self.leases.pinned(key):continue
                    off,count,_=self.entries.pop(key);self.release(off,count);self.evictions+=1
                    if sum(n//aligned for n,_ in self.by_size)>=len(keys):break
                if sum(n//aligned for n,_ in self.by_size)<len(keys):raise RuntimeError('Insufficient unleased contiguous extents')
            try:
                for key in keys:
                    off,count=self._allocate(size);acquired[key]=(off,count,size);self.reservations[key]=acquired[key]
                return acquired
            except BaseException:
                for key,(off,count,_) in acquired.items():self.reservations.pop(key);self.release(off,count)
                raise
    def publish(self,reserved):
        with self.lock:
            if any(self.reservations.get(k)!=v for k,v in reserved.items()):raise ValueError('Stale HBM reservation')
            for k,v in reserved.items():self.entries[k]=v;del self.reservations[k]
    def rollback(self,reserved):
        with self.lock:
            for k,v in reserved.items():
                if self.reservations.get(k)==v:
                    del self.reservations[k];self.release(v[0],v[1])
    def touch(self,key):
        with self.lock:self.entries.move_to_end(key)
    def exists(self,keys):
        with self.lock:return [k in self.entries for k in keys]
    def snapshot(self,keys):
        with self.lock:
            result=[self.entries[k] for k in keys]
            for k in keys:self.entries.move_to_end(k)
            return result
