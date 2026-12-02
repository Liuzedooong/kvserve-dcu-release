"""Combine CPU storage offsets/ordinal positions with validated DEVICE model rows."""
import triton
import triton.language as tl
from gpu_indices import DeviceRows

@triton.jit
def _gather(pairs,rows,N:tl.constexpr,COLUMN:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);p=tl.load(pairs+i*2+COLUMN,mask=i<N,other=0).to(tl.int64)
    value=tl.load(rows+p,mask=i<N,other=-1)
    tl.store(pairs+i*2+COLUMN,value,mask=i<N)

def upload_device_pairs(uploader,entries,rows,column):
    if not isinstance(rows,DeviceRows):raise TypeError('Validated device row capability required')
    tensor=rows.check()
    if tensor.device!=uploader.stream.device or tensor.dtype.__str__()!='torch.int64':raise ValueError('Wrong device row tensor')
    if any(type(e[column])!=int or not 0<=e[column]<len(rows) for e in entries):raise ValueError('Invalid row ordinal')
    pairs=uploader.upload_pairs(entries)
    with __import__('torch').cuda.stream(uploader.stream):
        if entries:_gather[(triton.cdiv(len(entries),256),)](pairs,tensor,len(entries),column,256,num_warps=4)
    return pairs
