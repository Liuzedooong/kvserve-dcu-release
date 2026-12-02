"""Optional per-rank transport allocation/worker locality; no host-wide policy."""
import os,ctypes,ctypes.util
import torch

def cpu_set(text):
    result=set()
    for part in text.strip().split(','):
        ends=part.split('-');result.update(range(int(ends[0]),int(ends[-1])+1))
    return result

def topology():
    hip=ctypes.CDLL('libamdhip64.so')
    hip.hipDeviceGetPCIBusId.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]
    bus=ctypes.create_string_buffer(32)
    if hip.hipDeviceGetPCIBusId(bus,32,torch.cuda.current_device()):raise RuntimeError('Cannot identify GPU PCI device')
    pci=bus.value.decode();root='/sys/bus/pci/devices/'+pci
    with open(root+'/numa_node') as f:node=int(f.read())
    with open(root+'/local_cpulist') as f:local=cpu_set(f.read())
    return pci,node,local

class TransportLocality:
    def __init__(self):self.info={'mode':os.environ.get('KVSERVE_NUMA_TRANSPORT','off')};self.saved=None;self.policy=None
    def __enter__(self):
        if self.info['mode']=='off':return self
        if self.info['mode']!='local':raise ValueError('NUMA transport must be off or local')
        pci,node,local=topology();allowed=os.sched_getaffinity(0);mask=local&allowed
        if node<0 or not mask:raise ValueError('GPU-local CPUs outside current process affinity')
        # Only narrow the current thread, and restore it after transport allocation.
        # I/O workers use the explicit per-process mask; model threads are untouched.
        libc=ctypes.CDLL(ctypes.util.find_library('numa') or 'libnuma.so.1',use_errno=True)
        self.saved=allowed;os.sched_setaffinity(0,mask)
        if not os.environ.get('KVSERVE_IO_CPUS','').strip():os.environ['KVSERVE_IO_CPUS']=','.join(map(str,sorted(mask)))
        self.info.update(pci=pci,numa_node=node,allocation_cpus=sorted(mask),io_cpus=os.environ['KVSERVE_IO_CPUS'])
        mode=ctypes.c_int();bits=(ctypes.c_ulong*16)()
        rc=libc.get_mempolicy(ctypes.byref(mode),bits,1024,None,0)
        self.info['policy_query_errno']=ctypes.get_errno() if rc else 0
        if rc==0:
            preferred=(ctypes.c_ulong*16)();preferred[node//64]=1<<(node%64)
            rc=libc.set_mempolicy(1,preferred,1024)
            self.info['preferred_policy_errno']=ctypes.get_errno() if rc else 0
            if rc==0:self.policy=(libc,mode.value,bits)
        return self
    def __exit__(self,*exc):
        try:
            if self.policy:
                libc,mode,bits=self.policy
                rc=libc.set_mempolicy(mode,bits if mode else None,1024)
                if rc:raise OSError(ctypes.get_errno(),'Cannot restore transport allocation memory policy')
        finally:
            if self.saved is not None:os.sched_setaffinity(0,self.saved)
