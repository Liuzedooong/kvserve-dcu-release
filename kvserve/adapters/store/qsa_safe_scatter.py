"""Deterministic duplicate-safe batched QSA writes; no CPU row loop."""
import json,os
from pathlib import Path
import torch
import triton
import triton.language as tl

@triton.jit
def _last(loc,winner,n,rows,ls,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    dest=tl.load(loc+i*ls,mask=i<n,other=0).to(tl.int64)
    dest=tl.minimum(tl.maximum(dest,0),rows-1)
    tl.atomic_max(winner+dest,i.to(tl.int32),mask=i<n,sem='relaxed')

@triton.jit
def _write(buffer,loc,values,winner,n,rows,ls,s0,s1,s2,D:tl.constexpr,C:tl.constexpr,BY_DEST:tl.constexpr,B:tl.constexpr):
    p=tl.program_id(0)
    if BY_DEST:
        dest=p;source=tl.load(winner+dest)
        valid=source>=0
    else:
        source=p
        dest=tl.load(loc+source*ls).to(tl.int64)
        dest=tl.minimum(tl.maximum(dest,0),rows-1)
        valid=tl.load(winner+dest)==source
    if valid:
        c=tl.program_id(1)*B+tl.arange(0,B)
        x=tl.load(values+source*s0+(c//D)*s1+(c%D)*s2,mask=c<C,other=0)
        tl.store(buffer+dest*C+c,x,mask=c<C)

def run(buffer,loc,values,winner):
    n=loc.numel();rows=buffer.shape[0];d=values.shape[-1] if values.ndim>1 else 1
    cols=buffer.numel()//rows
    s0=values.stride(0);s1=values.stride(1) if values.ndim==3 else 0
    s2=values.stride(-1) if values.ndim>1 else 0
    winner.fill_(-1)
    _last[(triton.cdiv(n,256),)](loc,winner,n,rows,loc.stride(0),256,num_warps=4)
    dest=rows<=n
    _write[(rows if dest else n,triton.cdiv(cols,128))](buffer,loc,values,winner,n,rows,loc.stride(0),s0,s1,s2,d,cols,dest,128,num_warps=4)

class SafeQSAScatter:
    def __init__(self,pool,event):
        from sglang.srt.mem_cache import qsa_kv_pool as module
        if getattr(module,'_kvserve_scatter_owner',None) is not None:raise RuntimeError('QSA scatter already installed')
        self.original=module._scatter_rows;self.event=event;self.default_enabled=os.environ.get('KVSERVE_QSA_SAFE_SCATTER','0')=='1';self.enabled=self.default_enabled;self.case=None;self.calls=0
        buffers=list(pool.qsa_key_state_buffer_pool)+list(pool.qsa_compressed_k_buffer_pool)+[pool.qsa_rope_position_buffer]
        self.buffers={b.data_ptr():b for b in buffers if b.numel()}
        self.winners={p:torch.empty(b.shape[0],dtype=torch.int32,device=b.device) for p,b in self.buffers.items()}
        self.bytes=sum(t.nbytes for t in self.winners.values())
        # Compile only on private destinations; live model cache bytes stay intact.
        warmed=set()
        for ptr,b in self.buffers.items():
            shape=tuple(b.shape[1:]);key=(b.dtype,shape,b.shape[0]<=500)
            if key in warmed:continue
            warmed.add(key);private=torch.zeros_like(b)
            for n in (500,1500,2000,8192):
                loc=torch.arange(n,device=b.device,dtype=torch.int64)%b.shape[0]
                values=torch.zeros((n,*shape),device=b.device,dtype=b.dtype)
                run(private,loc,values,self.winners[ptr])
                if len(shape)==1 and shape[0]==3:
                    positions=torch.zeros((3,n),device=b.device,dtype=b.dtype).transpose(0,1)
                    run(private,loc,positions,self.winners[ptr])
                    repeated=torch.zeros(n,device=b.device,dtype=b.dtype).unsqueeze(1).expand(n,3)
                    run(private,loc,repeated,self.winners[ptr])
                torch.cuda.current_stream(b.device).synchronize()
        module._kvserve_scatter_owner=self;module._scatter_rows=self.scatter
        event('qsa_safe_scatter_bound',workspace_bytes=self.bytes,buffers=len(self.buffers),enabled=False)
    def scatter(self,buffer,loc,values):
        if not self.enabled or loc.numel()<8:return self.original(buffer,loc,values)
        from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
        # Existing Decode graph capture semantics are unchanged in this candidate.
        if get_is_capture_mode():return self.original(buffer,loc,values)
        ptr=buffer.data_ptr()
        if (ptr not in self.buffers or not loc.is_cuda or not values.is_cuda or not buffer.is_contiguous()
                or loc.device!=buffer.device or values.device!=buffer.device
                or values.ndim not in (1,2,3) or loc.dtype not in (torch.int32,torch.int64)):
            return self.original(buffer,loc,values)
        loc=loc.reshape(-1);values=values.to(buffer.dtype)
        if loc.numel()!=values.shape[0]:raise ValueError('QSA scatter size mismatch')
        if (tuple(buffer.shape)!=tuple(self.buffers[ptr].shape)
                or tuple(values.shape[1:])!=tuple(buffer.shape[1:])):
            return self.original(buffer,loc,values)
        run(buffer,loc,values,self.winners[ptr]);self.calls+=1
    def apply(self):
        p=Path('/control/qsa-scatter.json')
        x=json.loads(p.read_text()) if p.exists() else {'enabled':self.default_enabled,'case_id':'default'}
        if set(x)!={'enabled','case_id'} or type(x['enabled'])!=bool or not isinstance(x['case_id'],str):raise ValueError('Invalid QSA scatter control')
        self.enabled=x['enabled'];self.case=x['case_id']
        self.event('qsa_safe_scatter_config',case_id=self.case,enabled=self.enabled,workspace_bytes=self.bytes,calls=self.calls)
