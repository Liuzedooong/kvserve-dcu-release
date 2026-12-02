"""Opt-in diagnostic spans; preserve offload ownership and completion semantics."""
import time,json,functools
from pathlib import Path
import torch

class TimedSemaphore:
    def __init__(self,inner,owner):self.inner=inner;self.owner=owner
    def acquire(self,*args,**kwargs):
        t=time.monotonic_ns()
        try:return self.inner.acquire(*args,**kwargs)
        finally:
            if self.owner.enabled:self.owner.emit('save_slot_wait',t)
    def release(self,*args,**kwargs):return self.inner.release(*args,**kwargs)

class Diagnostic:
    def __init__(self,owner):
        self.owner=owner;self.enabled=False;self.case='';self.pending=[]
    def emit(self,stage,t,**fields):
        self.owner._event('prefill_diag_cpu',case_id=self.case,stage=stage,start_ns=t,end_ns=time.monotonic_ns(),diagnostic_only=True,**fields)
    def wrap(self,obj,name,stage,gpu=False):
        old=getattr(obj,name)
        @functools.wraps(old)
        def call(*args,**kw):
            if not self.enabled:return old(*args,**kw)
            t=time.monotonic_ns();a=b=None
            if gpu:
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record(self.owner.encode_stream)
            try:return old(*args,**kw)
            finally:
                if b is not None:
                    b.record(self.owner.encode_stream);self.pending.append((self.case,stage,a,b))
                self.emit(stage,t)
        setattr(obj,name,call)
    def apply(self):
        # Called only after reset drained every storage stream and worker.
        for case,stage,a,b in self.pending:
            if not b.query():raise RuntimeError('Unfinished diagnostic span after cache drain')
            self.owner._event('prefill_diag_gpu',case_id=case,stage=stage,gpu_us=a.elapsed_time(b)*1000,diagnostic_only=True)
        self.pending=[]
        p=Path('/control/prefill-diag.json');x=json.loads(p.read_text()) if p.exists() else {}
        if set(x)-{'case_id','enabled'}:raise ValueError('Unknown diagnostic configuration')
        self.enabled=x.get('enabled',False);self.case=x.get('case_id','')
        if type(self.enabled)!=bool:raise ValueError('Diagnostic enabled must be boolean')
        self.owner._event('prefill_diag_config',case_id=self.case,enabled=self.enabled,diagnostic_only=True)

def install(owner):
    from parent_completed import Qwen38Linker
    d=Diagnostic(owner);owner._prefill_diag=d
    owner.save_slots=TimedSemaphore(owner.save_slots,d)
    d.wrap(owner.full_entry,'prepare_locations','source_or_destination_index')
    d.wrap(owner,'offload','offload_total')
    d.wrap(owner,'_save','save_worker_total')
    for name,c in owner.codecs.items():
        d.wrap(c,'enqueue_encode','encode_'+name,gpu=True)
    inner=owner.codecs['kv'].inner
    if hasattr(inner,'control'):
        d.wrap(inner.control,'capture','lc_graph_capture')
        d.wrap(inner.control,'encode','lc_native_launch_wait')
    # A bound method wrapper retains the existing derived reset/calibration chain.
    old=owner.reset
    def reset(*args,**kwargs):
        result=old(*args,**kwargs);d.apply();return result
    owner.reset=reset
