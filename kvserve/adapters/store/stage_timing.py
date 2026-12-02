"""Opt-in per-worker CPU/GPU spans. Resolve only after the owner has fenced its work."""
from contextlib import contextmanager,nullcontext
import threading
import time
import logging
import torch

class StageTiming:
    def __init__(self,enabled,event):self.enabled=enabled;self.event=event;self.local=threading.local()
    def span(self,name,stream,**fields):
        if not self.enabled:return nullcontext()
        return self._span(name,stream,fields)
    @contextmanager
    def _span(self,name,stream,fields):
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        start=time.monotonic_ns();a.record(stream)
        try:yield
        finally:
            b.record(stream)
            if not hasattr(self.local,'pending'):self.local.pending=[]
            self.local.pending.append((name,a,b,time.monotonic_ns()-start,fields))
    def finish(self):
        pending=getattr(self.local,'pending',[]);self.local.pending=[]
        for name,a,b,host_ns,fields in pending:
            try:
                # Measurement failure must never skip ownership cleanup.
                if not b.query():raise RuntimeError('Stage timing resolved before ownership fence')
                self.event('gpu_stage',stage=name,gpu_us=a.elapsed_time(b)*1000,host_submit_ns=host_ns,**fields)
            except Exception as error:logging.getLogger(__name__).warning('Stage timing unavailable: %s',error)
