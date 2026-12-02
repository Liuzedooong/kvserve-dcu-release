"""Bounded lossless event writer; formatting and disk writes leave the codec path."""
import json
import os
import queue
import threading
import time


def bind_io_thread():
    """Explicit affinity only; never use CPUs outside the task's assigned mask."""
    value=os.environ.get('KVSERVE_IO_CPUS','').strip()
    if not value:return
    wanted=set()
    for part in value.split(','):
        ends=part.split('-');wanted.update(range(int(ends[0]),int(ends[-1])+1))
    if not wanted or not wanted<=os.sched_getaffinity(0):raise ValueError('I/O CPU mask exceeds task affinity')
    os.sched_setaffinity(0,wanted)


class AsyncEvents:
    def __init__(self,path,rank,capacity=4096):
        self.file=open(path,'a',buffering=65536)
        self.rank=rank;self.queue=queue.Queue(capacity);self.error=None;self.closed=False
        self.worker=threading.Thread(target=self._run,name='kvserve-events',daemon=True);self.worker.start()
    def __call__(self,kind,**fields):
        if self.closed:raise RuntimeError('Event writer is closed')
        record=dict(event=kind,rank=self.rank,monotonic_ns=time.monotonic_ns(),thread_id=threading.get_native_id(),**fields)
        while True:
            if self.error:raise RuntimeError('Event writer failed') from self.error
            try:self.queue.put(record,timeout=.1);break
            except queue.Full:pass
    def _run(self):
        try:
            while True:
                first=self.queue.get()
                if first is None:break
                batch=[first];stop=False
                for _ in range(127):
                    try:item=self.queue.get_nowait()
                    except queue.Empty:break
                    if item is None:stop=True;break
                    batch.append(item)
                self.file.write(''.join(json.dumps(x)+'\n' for x in batch));self.file.flush()
                if stop:break
        except BaseException as error:self.error=error
        finally:self.file.close()
    def close(self):
        if self.closed:return
        self.closed=True
        while self.worker.is_alive():
            try:self.queue.put(None,timeout=.1);break
            except queue.Full:pass
        self.worker.join()
        if self.error:raise RuntimeError('Event writer failed') from self.error
