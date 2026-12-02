"""Vectorized, graph-submitted GDN codec preserving P/D INT4 room packets."""
import ctypes as C
import os
from pathlib import Path
import torch
from lc67_control import LC67Control
from fp8_headmix_base127 import mapped_pointer,bind,call,P,I

class PDGDN130:
    def __init__(self,state,stream,groups,row_bytes):
        self.state=state;self.stream=stream;self.groups=groups;self.row_bytes=row_bytes
        root=Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])
        self.lib=C.CDLL(str(root/'libpd-gdn130.so'))
        self.fn=bind(self.lib,('pd_conv130' if state.dtype==torch.bfloat16 else 'pd_gdn130'),[P,P,P,C.c_int64,C.c_int64,I,I,I,P,I,P])
        ctrl=C.CDLL(str(root/'libpage-control-batch-1.so'))
        self.controls=[LC67Control(ctrl,stream),LC67Control(ctrl,stream)]
        self.args=torch.empty(2,dtype=torch.int64,pin_memory=True);self.ptr=mapped_pointer(self.args)
        self.host=(C.c_int64*2).from_address(self.args.data_ptr())
        self.done=torch.empty(1,device=state.device,dtype=torch.int32)
        self.wireptr=None
    def run(self,wire,slot,room,encode):
        if self.wireptr not in (None,wire.data_ptr()):raise ValueError('GDN graph wire address changed')
        self.wireptr=wire.data_ptr();self.host[0]=slot;self.host[1]=room
        c=self.controls[int(encode)]
        c.capture(1,self.done.data_ptr(),lambda:call(self.fn,self.state.data_ptr(),wire.data_ptr(),self.ptr,
                    self.state.stride(0),self.state.stride(1),self.groups,self.row_bytes,self.state.shape[0],
                    self.done.data_ptr(),int(encode),self.stream.cuda_stream))
        value=c.encode(1)[0]
        if not encode and value:raise RuntimeError('Missing or stale GDN room packet')
        # Publish-to-CPU completion does not replace the external transport fence.
        self.stream.synchronize()


class PDGDNFull130:
    """One native graph owns recurrent + conv; checks both room headers."""
    def __init__(self,recurrent,conv):
        self.parts=(recurrent,conv);self.stream=recurrent.stream
        if conv.stream!=self.stream:raise ValueError('GDN stream mismatch')
        self.args=recurrent.args;self.ptr=recurrent.ptr;self.host=recurrent.host
        self.done=torch.empty(2,dtype=torch.int32,device=recurrent.state.device)
        ctrl=C.CDLL(str(Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])/'libpage-control-batch-1.so'))
        self.controls=[LC67Control(ctrl,self.stream),LC67Control(ctrl,self.stream)]
        self.addresses=None
    def run(self,wire,convwire,slot,room,encode):
        addresses=(wire.data_ptr(),convwire.data_ptr())
        if self.addresses not in (None,addresses):raise ValueError('Full GDN wire lifetime')
        self.addresses=addresses;self.host[0]=slot;self.host[1]=room
        def launch():
            for i,(part,address) in enumerate(zip(self.parts,addresses)):
                call(part.fn,part.state.data_ptr(),address,self.ptr,part.state.stride(0),part.state.stride(1),
                     part.groups,part.row_bytes,part.state.shape[0],self.done.data_ptr()+i*4,int(encode),self.stream.cuda_stream)
        control=self.controls[int(encode)]
        control.capture(2,self.done.data_ptr(),launch)
        values=control.encode(2)
        if not encode and any(values):raise RuntimeError('Missing or stale full GDN room packet')
        self.stream.synchronize()
