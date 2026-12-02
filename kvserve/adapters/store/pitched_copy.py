"""Copy registered padded CPU packet rows without an intermediate CPU packing pass."""
import ctypes
from functools import lru_cache
import torch

@lru_cache(maxsize=1)
def hip():
    lib=ctypes.CDLL('libamdhip64.so')
    lib.hipMemcpy2DAsync.argtypes=[ctypes.c_void_p,ctypes.c_size_t,ctypes.c_void_p,ctypes.c_size_t,
        ctypes.c_size_t,ctypes.c_size_t,ctypes.c_int,ctypes.c_void_p]
    lib.hipMemcpy2DAsync.restype=ctypes.c_int
    return lib

def copy_packet_ranges(wire,host,stream,spans=None):
    if (wire.dtype!=torch.uint8 or host.dtype!=torch.uint8 or not wire.is_cuda or host.is_cuda
            or not host.is_pinned() or wire.ndim!=2 or host.ndim!=2 or host.stride(1)!=1
            or not wire.is_contiguous() or host.shape[0]>wire.shape[0] or host.shape[1]!=wire.shape[1]):
        raise ValueError('Invalid registered pitched packet copy')
    size=wire.shape[1];spans=spans or [(0,size)]
    for offset,length in spans:
        length=min(length,size-offset)
        if length<=0:continue
        if offset<0 or offset+length>size:raise ValueError('Copy range outside packet')
        result=hip().hipMemcpy2DAsync(wire.data_ptr()+offset,wire.stride(0),host.data_ptr()+offset,
            host.stride(0),length,host.shape[0],1,stream.cuda_stream)
        if result:raise RuntimeError(f'hipMemcpy2DAsync failed: {result}')
    done=torch.cuda.Event();done.record(stream);return done
