"""Compatible old-SGLang completion counter carrying GPU events to the model stream."""
import logging,time
import torch
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import LayerWiseLoadCounter
logger=logging.getLogger(__name__)

class DeviceEventCounter(LayerWiseLoadCounter):
    def __init__(self,*args,event=None,**kwargs):
        super().__init__(*args,**kwargs);self.profile_event=event
    def complete_event(self,index,layer,event):
        self.futures[index][layer].set_result(event)
        if self.profile_event:self.profile_event('layer_ready_host',batch=index,layer=layer)
    def wait_until(self,threshold):
        index=self.consumer_index;futures=self.futures.get(index)
        if futures is None:return
        try:
            started=time.monotonic_ns();was_ready=futures[threshold].done()
            event=futures[threshold].result()
            if self.profile_event:self.profile_event('layer_wait_host',batch=index,layer=threshold,was_ready=was_ready,wait_ns=time.monotonic_ns()-started)
            if event is not None:torch.cuda.current_stream().wait_event(event)
        except BaseException as error:
            if index not in self.reported:
                self.reported.add(index);logger.error('KVServe layer load failed for batch %s: %s',index,error)
            error.__traceback__=None
        finally:
            if threshold==self.num_layers-1:
                self.futures.pop(index,None);self.reported.discard(index)
