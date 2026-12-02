"""Dynamic model rows remain on device; CPU receives only a validation verdict."""
from dataclasses import dataclass
import torch
import triton
import triton.language as tl

@triton.jit
def _pages(indices,out,bad,PAGES:tl.constexpr,ROWS:tl.constexpr):
    p=tl.program_id(0);lane=tl.arange(0,64);first=tl.load(indices+p*64).to(tl.int64)
    x=tl.load(indices+p*64+lane).to(tl.int64)
    if (first<0)|(first%64!=0)|(first//64>=ROWS)|(tl.sum((x!=first+lane).to(tl.int32),0)>0):tl.atomic_max(bad,1)
    tl.store(out+p,first//64)

@triton.jit
def _state(indices,out,bad,N:tl.constexpr,ROWS:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);row=tl.load(indices+i,mask=i<N,other=0).to(tl.int64)
    if tl.sum((((row<0)|(row>=ROWS))&(i<N)).to(tl.int32),0)>0:tl.atomic_max(bad,1)
    tl.store(out+i,row,mask=i<N)

@triton.jit
def _bind(rows,sources,owners,output,bad,N:tl.constexpr,MAX_ROW:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);row=tl.load(rows+i,mask=i<N,other=0).to(tl.int64)
    source=tl.load(sources+i,mask=i<N,other=0).to(tl.int64)
    valid=(i<N)&(row>=0)&(row<MAX_ROW)
    previous=tl.atomic_cas(owners+tl.where(valid,row,MAX_ROW+i%B),tl.full((B,),-1,tl.int64),source,sem='relaxed')
    conflict=(valid&(previous!=-1)&(previous!=source))|((i<N)&~valid)
    if tl.sum(conflict.to(tl.int32),0)>0:tl.atomic_max(bad,1)
    winner=valid&(previous==-1)
    tl.store(output+i,tl.where(winner,row,-1),mask=i<N)

@dataclass(frozen=True)
class DeviceRows:
    tensor:object
    limit:int
    owner:object
    generation:int
    deduplicated:bool=False
    def check(self):
        if self.owner.generation!=self.generation:raise ValueError('Stale GPU row plan')
        return self.tensor
    def __len__(self):return self.tensor.numel()
    def slice(self,first,last):return DeviceRows(self.check()[first:last],self.limit,self.owner,self.generation,self.deduplicated)

@dataclass(frozen=True)
class GPUIndexPlan:
    full:dict
    state:dict
    verdict_bytes:int=4

class GPUIndices:
    def __init__(self,workspaces,stream,full_rows,state_rows,can_bind=True):
        self.workspace=workspaces;self.stream=stream;self.limits={'kv':full_rows,'state':state_rows}
        self.capacity=workspaces['rows_gpu'].numel()
        self.rows=workspaces['rows_gpu'];self.join=workspaces['full'];self.state_join=workspaces['state']
        with torch.cuda.stream(stream):
            self.bad=torch.empty(1,dtype=torch.int32,device=stream.device)
            self.owner={n:torch.empty(count+256,dtype=torch.int64,device=stream.device) for n,count in self.limits.items()} if can_bind else {}
            self.winners=torch.empty(self.capacity,dtype=torch.int64,device=stream.device) if can_bind else None
        self.host_bad=torch.empty(1,dtype=torch.int32,pin_memory=True)
        self.generation=0

    def _verdict(self):
        with torch.cuda.stream(self.stream):self.host_bad.copy_(self.bad,non_blocking=True)
        done=torch.cuda.Event();done.record(self.stream);done.synchronize()
        if int(self.host_bad[0]):raise ValueError('Invalid/conflicting GPU-resident model indices')

    def prepare(self,items):
        self.generation+=1
        seen=set();full=[];state=[];fl=[];sl=[]
        for rid,kv,gdn in items:
            if rid in seen:raise ValueError('Duplicate request')
            seen.add(rid)
            if kv is not None:
                x=kv.device_indices
                if x.dtype not in (torch.int32,torch.int64) or not x.is_cuda or x.numel()!=len(kv.keys)*64:raise ValueError('Incomplete FULL index pages')
                full.append(x.flatten());fl.append((rid,len(kv.keys)))
            if gdn is not None:
                x=gdn.device_indices
                if x.dtype not in (torch.int32,torch.int64) or not x.is_cuda or not x.numel():raise ValueError('Invalid state indices')
                state.append(x.flatten());sl.append((rid,x.numel()))
        if any(x.device!=self.stream.device for x in full+state):raise ValueError('Wrong GPU index device')
        if len({x.dtype for x in full})>1:raise ValueError('Mixed FULL index types')
        pages=sum(n for _,n in fl);slots=sum(n for _,n in sl)
        if pages+slots>self.capacity:raise ValueError('GPU row workspace exceeded')
        with torch.cuda.stream(self.stream):
            self.bad.zero_()
            if full:
                n=sum(x.numel() for x in full)
                if n>self.join.numel():raise ValueError('GPU token-index workspace exceeded')
                joined=self.join[:n];torch.cat(full,out=joined)
                _pages[(pages,)](joined,self.rows,self.bad,pages,self.limits['kv'],num_warps=1)
            at=pages
            for x in state:
                _state[(triton.cdiv(x.numel(),256),)](x,self.rows[at:at+x.numel()],self.bad,x.numel(),self.limits['state'],256,num_warps=4)
                at+=x.numel()
        self._verdict();fr={};sr={};at=0
        for rid,n in fl:fr[rid]=DeviceRows(self.rows[at:at+n],self.limits['kv'],self,self.generation);at+=n
        for rid,n in sl:sr[rid]=DeviceRows(self.rows[at:at+n],self.limits['state'],self,self.generation);at+=n
        return GPUIndexPlan(fr,sr)

    def bind(self,groups):
        """GPU dedup/conflict detection over the WHOLE cohort, before any target write.
        CPU source IDs are storage metadata, never dynamic GPU model rows.
        """
        result={};at=0
        with torch.cuda.stream(self.stream):
            self.bad.zero_()
            for name,(keys,rows) in groups.items():
                rows=rows.check();n=rows.numel()
                if len(keys)!=n:raise ValueError('Source ID/target row count mismatch')
                ids={};source_ids=[ids.setdefault(key,len(ids)) for key in keys]
                # Reuse the token input workspace after page validation has finished.
                cpu=torch.tensor(source_ids,dtype=torch.int64,pin_memory=True,device='cpu')
                source=self.join[at:at+n]
                source.copy_(cpu,non_blocking=True)
                self.owner[name].fill_(-1)
                out=self.winners[at:at+n]
                if n:_bind[(triton.cdiv(n,256),)](rows,source,self.owner[name],out,self.bad,n,self.limits[name],256,num_warps=4)
                result[name]=DeviceRows(out,self.limits[name],self,self.generation,True);at+=n
                # Keep pinned metadata alive through its H2D copy.
                if not hasattr(self,'pending_sources'):self.pending_sources=[]
                self.pending_sources.append(cpu)
        self._verdict();self.pending_sources=[]
        return result
