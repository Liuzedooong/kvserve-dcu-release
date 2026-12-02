"""Lossless PLE tail on the unchanged selected153 GDN130 INT4 packet.

The existing native codec already accepts an explicit row stride. Only the
stride grows: its quantization, descriptors and payload offsets stay unchanged.
"""
from storage_gdn130 import StorageGDN as Original
from codec import ObjectCodec
import torch

def install_ple_wait(reqpool):
    """PLE is consumed before layer zero; wait for its restored row there."""
    if getattr(reqpool,'_store_ple_wait_installed',False):return
    original=reqpool.get_ngram_context
    def get_context(*args,**kwargs):
        counter=reqpool.layer_transfer_counter
        if counter is not None:counter.wait_until(0)
        return original(*args,**kwargs)
    reqpool.get_ngram_context=get_context
    reqpool._store_ple_wait_installed=True

class StorageGDN(Original):
    def __init__(self,groups,stream,kind):
        super().__init__(groups[:2],stream,kind)
        self.ple_tail=ObjectCodec(groups[2:],stream) if len(groups)>2 else None
        self.ple_bytes=0 if self.ple_tail is None else self.ple_tail.payload_bytes
        self.gdn_payload_bytes=self.payload_bytes
        if self.ple_tail is not None:
            self.payload_bytes+=self.ple_bytes
            self.raw_bytes+=self.ple_tail.raw_bytes
            with torch.cuda.stream(stream):
                for _,_,quant,_,meta in self.ple_tail.groups:
                    assert not quant
                    meta[3].add_(self.gdn_payload_bytes)
            self.ple_tail.payload_bytes=self.payload_bytes
            stream.synchronize()
    def encode(self,wire,rows):
        super().encode(wire,rows)
        if self.ple_tail is not None:self.ple_tail.encode(wire,rows)
    def decode(self,wire,entries):
        super().decode(wire,entries)
        if self.ple_tail is not None:self.ple_tail.decode(wire,entries)

