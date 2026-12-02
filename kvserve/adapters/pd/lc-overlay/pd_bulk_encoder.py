"""Batch the existing selected153 32-page kernels without changing packet math.

One graph encodes an entire P/D frame, compacts its packet bytes, then publishes
all lengths. Pinned inputs are retained until native completion. Outer RDMA ACK
continues to own output-buffer lifetime.
"""
import ctypes as C
import os
from pathlib import Path
import torch
from fp8_headmix_base127 import bind,call,mapped_pointer,P,I
from fp8_headmix_codec_v127 import CAPACITY

class BulkEncoder:
 def __init__(self,codec,max_pages):
  assert 1<=max_pages<=512
  self.codec=codec;self.stream=codec.stream;self.limit=max_pages
  root=Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])
  self.lib=C.CDLL(str(root/'libpd-bulk-control.so'))
  self.ops=C.CDLL(str(root/'libpd-bulk-packet.so'))
  self.create=self.lib.lc67_control_create;self.create.argtypes=[];self.create.restype=P
  self.begin=bind(self.lib,'lc67_capture_begin',[P,P])
  self.end=bind(self.lib,'lc67_capture_end',[P,P,P,I])
  self.abort=bind(self.lib,'lc67_capture_abort',[P,P])
  self.launch=bind(self.lib,'lc67_encode_launch_wait',[P,P,I,P,C.c_uint])
  self.destroy=bind(self.lib,'lc67_control_destroy',[P,P])
  self.copy=bind(self.ops,'pd_bulk_copy_lengths',[P,P,I,P])
  self.compact=bind(self.ops,'pd_bulk_compact',[P,P,P,P,I,I,P])
  self.host=torch.empty(max_pages+3,dtype=torch.int64,pin_memory=True)
  self.values=(C.c_int64*(max_pages+3)).from_address(self.host.data_ptr())
  self.row_pointer=mapped_pointer(self.host)
  with torch.cuda.stream(self.stream):
   self.wire=torch.empty((max_pages,CAPACITY),device=codec.device,dtype=torch.uint8)
   self.used=torch.empty(max_pages,device=codec.device,dtype=torch.int32)
   self.offsets=torch.empty(max_pages,device=codec.device,dtype=torch.int64)
  self.lengths=(I*512)();self.controls={};self.failed=False

 def _kernels(self,frame,count):
  c=self.codec;stream=self.stream.cuda_stream;saved=c.row_address
  try:
   for first in range(0,count,32):
    n=min(32,count-first);c.row_address=self.row_pointer+first*8
    c._launch_encode(self.wire[first:],n)
    call(self.copy,self.used.data_ptr()+first*4,c.used.data_ptr(),n,stream)
   call(self.compact,self.wire.data_ptr(),frame.data_ptr(),self.used.data_ptr(),self.offsets.data_ptr(),count,CAPACITY,stream)
  finally:c.row_address=saved

 def encode(self,frame,rows):
  if self.failed:raise RuntimeError('Poisoned bulk encoder')
  count=len(rows)
  if not 1<=count<=self.limit or any(not 0<=r<self.codec.blocks for r in rows):raise ValueError('Bulk row bounds')
  for i,r in enumerate(rows):self.values[i]=r
  for i in range(count,(count+3)//4*4):self.values[i]=rows[-1]
  self.codec._encoder()
  key=(frame.data_ptr(),count)
  stream=self.stream.cuda_stream
  try:
   if key not in self.controls:
    control=self.create()
    if not control:raise RuntimeError('Bulk control allocation')
    self.controls[key]=control
    self._kernels(frame,count);self.stream.synchronize()
    call(self.begin,control,stream)
    try:self._kernels(frame,count);call(self.end,control,stream,self.used.data_ptr(),count)
    except BaseException:self.abort(control,stream);raise
   call(self.launch,self.controls[key],stream,count,self.lengths,20000)
   sizes=list(self.lengths[:count])
   if any(not 15864<=n<=CAPACITY for n in sizes):raise ValueError('Bulk packet size')
   return sizes
  except BaseException:
   self.failed=True
   # Drain before any encoder-owned descriptor or intermediate buffer dies.
   self.stream.synchronize()
   raise

 def close(self):
  self.stream.synchronize()
  for control in self.controls.values():call(self.destroy,control,self.stream.cuda_stream)
  self.controls.clear()
