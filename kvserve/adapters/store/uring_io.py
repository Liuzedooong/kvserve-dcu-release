"""Optional fragmentation-aware asynchronous READV batch; ctypes releases the GIL."""
import ctypes
from pathlib import Path
import os
from functools import lru_cache

class IOVec(ctypes.Structure):
    _fields_=[('base',ctypes.c_void_p),('length',ctypes.c_size_t)]
class ReadSpec(ctypes.Structure):
    _fields_=[('iov',ctypes.POINTER(IOVec)),('count',ctypes.c_uint),('offset',ctypes.c_uint64),('expected',ctypes.c_uint64)]

@lru_cache(maxsize=1)
def library():
    path=Path(os.environ.get('KVSERVE_DCU_NATIVE_DIR','/native'))/'libkvserve_uring_io.so'
    lib=ctypes.CDLL(str(path),use_errno=True)
    lib.kv_uring_readv.argtypes=[ctypes.c_int,ctypes.POINTER(ReadSpec),ctypes.c_uint]
    lib.kv_uring_readv.restype=ctypes.c_int
    return lib

def read_batch(fd,segments):
    arrays=[];specs=[]
    for offset,targets in segments:
        array=(IOVec*len(targets))(*(IOVec(address,length) for address,length in targets));arrays.append(array)
        specs.append(ReadSpec(array,len(targets),offset,sum(n for _,n in targets)))
    metadata=(ReadSpec*len(specs))(*specs)
    if library().kv_uring_readv(fd,metadata,len(specs))<0:
        error=ctypes.get_errno();raise OSError(error,os.strerror(error))
