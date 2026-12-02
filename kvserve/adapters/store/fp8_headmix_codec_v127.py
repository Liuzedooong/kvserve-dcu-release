"""Private submission-path candidate; identical GPU graph and completion semantics."""
from fp8_headmix_base127 import *
import fp8_headmix_base127 as B

class FastCodec(B.LC67Codec):
    def _encoder(self):
        super()._encoder()
        if hasattr(self,'_submission_cache'):return
        self._submission_cache=(self.control.functions['lc67_encode_launch_wait'],self.control.handle,self.stream.cuda_stream,self.host_rows.data_ptr(),self.wire.data_ptr())
    def encode(self,wire,rows):
        if self.closed or self.failed:raise RuntimeError('LC67 codec is unavailable')
        count=len(rows)
        if not 1<=count<=32:raise ValueError('LC67 rows')
        if not self.encoder_ready:self._encoder()
        fn,handle,stream,hostrows,wireptr=self._submission_cache
        if wire.data_ptr()!=self.wire.data_ptr():raise ValueError('LC67 graph wire address changed')
        if not ('descriptors' in OPTIONS and 'hostfast' in OPTIONS and 'mapped' in OPTIONS and count in self.control.counts and torch.cuda.current_device()==self.device.index):return super().encode(wire,rows)
        self.lengths=None
        if self._fast_rows(rows,hostrows,self.blocks)!=count:raise RuntimeError('Native row count mismatch')
        try:
            if not handle or self.control.handle!=handle:raise RuntimeError('LC67 controller is closed')
            rc=fn(handle,stream,count,self.control.lengths,20000)
            if rc:raise RuntimeError(('lc67_encode_launch_wait',rc))
            self.lengths=list(self.control.lengths[:count])
        except BaseException:
            self.failed=True;raise
        self.last_count=count;self.calls+=1
        self.stats['lc67_front_calls']+=2;self.stats['lc1663_encode_calls']+=2

class LC67Codec(FastCodec):
    qsa_peak16=True
    group_metadata=True
    def __init__(self,groups,stream,head_levels=None):
        super().__init__(groups,stream,head_levels)
        root=Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])
        self.packet127=C.CDLL(str(root/os.environ.get('TRANSFER_PACKET_LIB','libgroup127-packet.so')))
        self.finish_packet=bind(self.packet127,'headmix_finish_packetfast',[P]*10+[I,I,P])
    def restore_resident(self,*args):raise NotImplementedError('Grouped four-page wire format is private; storage adapter not integrated')
    def prepare_resident_layers(self,*args):raise NotImplementedError('Grouped four-page wire format is private; storage adapter not integrated')
