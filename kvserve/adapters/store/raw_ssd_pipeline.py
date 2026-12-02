"""RAW-only SSD pipeline: two pending reads per component, bounded arenas."""
from collections import deque
import torch


def restore_raw_groups(self,groups):
    parts=[]
    for name,keys,targets in groups:
        if len(keys)!=len(targets):raise ValueError('RAW key/target mismatch')
        width=self.widths[name]
        parts.append([(name,keys[i:i+width],targets[i:i+width]) for i in range(0,len(keys),width)])
    chunks=[]
    for i in range(max((len(p) for p in parts),default=0)):
        chunks.extend(p[i] for p in parts if i<len(p))
    pending={name:deque(i for i,c in enumerate(chunks) if c[0]==name)
             for name in dict.fromkeys(c[0] for c in chunks)}
    jobs={};states={};counts={name:0 for name in pending};inflight=[]

    def pump(name):
        if not pending[name]:return
        i=pending[name].popleft();_,keys,_=chunks[i]
        bank=counts[name]%self.ssd.depth;counts[name]+=1
        previous=states.get((name,bank))
        if previous is not None:previous['host_free'].synchronize()
        job=self.ssd.submit(name,[self._key(name,k) for k in keys],bank)
        jobs[i]=(job,bank);inflight.append(job)

    try:
        # Bound each component independently. A large GDN read must not stop
        # the next FULL read being queued, and a one-component tail must never
        # enqueue two readers into the same pinned buffer.
        for _ in range(self.ssd.depth):
            for name in pending:pump(name)
        for i,(name,keys,targets) in enumerate(chunks):
            job,bank=jobs.pop(i);host=job.result()
            c=self.restore_codecs[name];wire=self.receive[name][bank]
            if (host.dtype!=torch.uint8 or host.is_cuda or not host.is_pinned()
                    or host.ndim!=2 or host.shape!=(len(keys),c.payload_bytes)
                    or not host.is_contiguous()):
                raise ValueError('RAW requires its aligned contiguous pinned packets')
            previous=states.get((name,bank))
            if previous is not None:self.copy_stream.wait_event(previous['decoded'])
            with torch.cuda.stream(self.copy_stream):
                with self.timings.span('H2D',self.copy_stream,object_kind=name,objects=len(keys)):
                    wire[:len(keys)].copy_(host,non_blocking=True)
                    copied=torch.cuda.Event();copied.record(self.copy_stream)
            self.stream.wait_event(copied)
            pairs=[(slot*c.payload_bytes,row) for slot,rows in enumerate(targets) for row in rows]
            with self.timings.span('restore_staging',self.stream,object_kind=name,objects=len(keys)):
                done=self.direct[name].restore(wire,pairs)
            states[(name,bank)]={'host_free':copied,'decoded':done}
            self._event('restore_enqueue',object_kind=name,objects=len(keys),ssd=True,buffer=bank,raw_pipeline=True)
            pump(name)
    except BaseException:
        for job in inflight:
            try:job.result()
            except BaseException:pass
        self._fence(self.copy_stream,self.stream)
        raise
