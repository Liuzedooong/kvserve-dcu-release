"""One same-budget HBM residency namespace: LRU only, no reject-on-full path."""
from collections import OrderedDict
import threading
import torch
from safe_leases import RequestLeases


class UnifiedHBMPool:
    def __init__(self, size, device):
        self.buffer = torch.zeros(size,dtype=torch.uint8,device=device)
        self.free = [(0,size)]
        self.entries = OrderedDict()
        self.leases = RequestLeases()
        self.evictions = 0
        self.lock = threading.RLock()

    def release(self, offset, size):
        self.free.append((offset,size))
        merged=[]
        for start,count in sorted(self.free):
            if merged and merged[-1][0]+merged[-1][1] == start:
                previous,length=merged.pop()
                merged.append((previous,length+count))
            else:
                merged.append((start,count))
        self.free=merged

    def allocate(self, key, size):
        aligned=(size+4095)//4096*4096
        while True:
            for i,(offset,count) in enumerate(self.free):
                if count>=aligned:
                    self.free[i:i+1]=[(offset+aligned,count-aligned)] if count>aligned else []
                    return offset,aligned
            victim=next((k for k in self.entries if not self.leases.pinned(k)),None)
            if victim is None:
                raise RuntimeError('All HBM entries leased; no legal LRU victim. No rejection fallback.')
            offset,length,_=self.entries.pop(victim)
            self.release(offset,length)
            self.evictions += 1

    def touch(self,key):
        self.entries.move_to_end(key)

