import ctypes as C
from pathlib import Path
import torch
from native_codec import HybridCodec as Baseline
from fp8_headmix_base127 import mapped_pointer,bind,call,P,I
from lc67_control import LC67Control

class HybridCodec(Baseline):
 def __init__(self,groups,stream,kind):
  assert kind=='state'
  super().__init__(groups,stream,kind)
  self.parts=list(groups[0][1])+list(groups[1][1]);assert len(self.parts)==72
  tp=torch.distributed.get_world_size()
  recurrent,conv={4:(196608,7680),8:(98304,3840)}[tp]
  assert all(t[0].numel()==recurrent and t.dtype==torch.float32 for t in self.parts[:36])
  assert all(t[0].numel()==conv and t.dtype==torch.bfloat16 for t in self.parts[36:])
  self.lib=C.CDLL(str(Path(__import__('os').environ['KVSERVE_DCU_NATIVE_DIR'])/'libgdn130.so'))
  self.ef=bind(self.lib,'gdn_encode',[P,P,P,I,P,I,P]);self.df=bind(self.lib,'gdn_decode',[P,P,P,I,P,I,P])
  ctrl=C.CDLL(str(Path(__import__('os').environ['KVSERVE_DCU_NATIVE_DIR'])/'libpage-control-batch-1.so'))
  self.enc=LC67Control(ctrl,stream);self.dec=LC67Control(ctrl,stream);self._ctrl=ctrl;self._dec_by_wire={}
  self.hostrows=torch.empty(4,dtype=torch.int64,pin_memory=True)
  self.hostpairs=torch.empty((4,2),dtype=torch.int64,pin_memory=True)
  self.rowptr=mapped_pointer(self.hostrows);self.pairptr=mapped_pointer(self.hostpairs)
  self.hr=(C.c_int64*4).from_address(self.hostrows.data_ptr());self.hp=(C.c_int64*8).from_address(self.hostpairs.data_ptr())
  offsets=[]
  for dtype,ts,quant,lengths,meta in self.other.groups:
   offsets.extend(zip(meta[3].cpu().tolist(),meta[4].cpu().tolist()))
  convraw=sum(t[0].nbytes for t in self.parts[36:]);at=0
  for t in self.parts[36:]:
   offsets.append((self.other_bytes+at//2,self.other_bytes+convraw//4+at//128*4));at+=t[0].numel()
  assert len(offsets)==72
  descriptors=[[t.data_ptr(),t.stride(0)*t.element_size(),t[0].numel(),co,so,t.element_size()] for t,(co,so) in zip(self.parts,offsets)]
  with torch.cuda.stream(stream):
   self.desc=torch.tensor(descriptors,dtype=torch.int64,device=stream.device)
   self.used=torch.empty(4,dtype=torch.int32,device=stream.device)
   self.done=torch.empty(4,dtype=torch.int32,device=stream.device)
  stream.synchronize();self.closed=False
 def bind(self,wire):self.wire=wire
 def encode(self,wire,rows):
  assert not self.closed and wire.data_ptr()==self.wire.data_ptr() and 1<=len(rows)<=4
  for i,r in enumerate(rows):
   if not 0<=r<self.parts[0].shape[0]:raise ValueError('source row')
   self.hr[i]=r
  n=len(rows)
  self.enc.capture(n,self.used.data_ptr(),lambda:call(self.ef,self.desc.data_ptr(),self.rowptr,wire.data_ptr(),self.payload_bytes,self.used.data_ptr(),n,self.stream.cuda_stream))
  rc=self.enc.functions['lc67_encode_launch_wait'](self.enc.handle,self.stream.cuda_stream,n,self.enc.lengths,20000)
  if rc:raise RuntimeError(('GDN encode completion',rc))
 def decode(self,wire,entries):
  assert not self.closed and 1<=len(entries)<=4
  if wire.data_ptr() not in self._dec_by_wire:self._dec_by_wire[wire.data_ptr()]=LC67Control(self._ctrl,self.stream)
  decoder=self._dec_by_wire[wire.data_ptr()]
  for i,(src,dst) in enumerate(entries):
   if not 0<=src<4 or not 0<=dst<self.parts[0].shape[0]:raise ValueError('restore row')
   self.hp[2*i]=src;self.hp[2*i+1]=dst
  n=len(entries)
  decoder.capture(n,self.done.data_ptr(),lambda:call(self.df,self.desc.data_ptr(),self.pairptr,wire.data_ptr(),self.payload_bytes,self.done.data_ptr(),n,self.stream.cuda_stream))
  rc=decoder.functions['lc67_encode_launch_wait'](decoder.handle,self.stream.cuda_stream,n,self.dec.lengths,20000)
  if rc:raise RuntimeError(('GDN decode completion',rc))
 def close(self):
  if not self.closed:self.stream.synchronize();self.enc.close();self.dec.close();[c.close() for c in self._dec_by_wire.values()];self.closed=True

class StorageGDN(HybridCodec):
 backend='selected153_gdn130_INT4_native'
 restore_returns_completion=True
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self.wire_rows=4
  self.calls=0;self.decode_calls=0;self.stats={'gdn130_encode':0,'gdn130_decode':0}
 def encode(self,wire,rows):
  super().encode(wire,rows);self.calls+=1;self.stats['gdn130_encode']+=1
 def decode(self,wire,entries):
  super().decode(wire,entries);self.decode_calls+=1;self.stats['gdn130_decode']+=1
 def restore(self,wire,pairs):
  if any(o<0 or o%self.payload_bytes or o//self.payload_bytes>=min(4,wire.shape[0]) or r<0 or r>=self.parts[0].shape[0] for o,r in pairs):raise ValueError('GDN restore range')
  for first in range(0,len(pairs),4):self.decode(wire,[(o//self.payload_bytes,r) for o,r in pairs[first:first+4]])
  event=torch.cuda.Event();event.record(self.stream);return event
