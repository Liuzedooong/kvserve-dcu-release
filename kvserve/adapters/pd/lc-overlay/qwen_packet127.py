"""P/D framing for the verified 12-layer FP8 main-KV + QSA codec.

The codec math and packet contents are unchanged from v127. This adapter only
compacts valid packet bytes for RDMA and restores their four-page anchor layout.
The outer Mooncake ready/ACK protocol still owns buffer lifetime.
"""
import ctypes as C
import hashlib
import logging
import os
import time
from pathlib import Path
import torch
from qwen_mixhq_profile import kv_head_for_rank, levels_for_head
from storage_selected153 import StorageCodec
from fp8_headmix_codec_v127 import CAPACITY
from fp8_headmix_base127 import mapped_pointer, bind, call, P, I

log=logging.getLogger(__name__)
FORMAT='selected153-full-pd-v2'

class PacketFrames:
    mixhq=True
    def __init__(self,runtime,layout,views,rank,max_pages,cache_dtype,*,tp_size,pool):
        self.runtime=runtime
        self.max_pages=int(os.environ.get("KVSERVE_PD_FRAME_PAGES","128"))
        if self.max_pages not in (128,256,512):raise ValueError("Unsupported packet frame pages")
        if not self.max_pages:raise ValueError('Packet framing requires four pages')
        sides={'k':{},'v':{}}
        for (_,part,layer,dtype,shape,page_bytes),view in zip(layout,views,strict=True):
            wanted=(1,64,256) if part=='k' else (1,256,64)
            allowed=(wanted,(1,256)) if part=='k' else (wanted,)
            if tuple(shape) not in allowed or page_bytes!=16384:raise ValueError(('FP8 P/D layout',part,shape))
            sides[part][int(layer)]=view.view(torch.uint8).reshape(-1,*wanted)
        layers=sorted(sides['k'])
        if layers!=sorted(sides['v']) or len(layers)!=12:raise ValueError('P/D requires all 12 attention layers')
        full=[sides[p][l] for l in layers for p in ('k','v')]
        qsa=list(pool.qsa_compressed_k_buffer_pool)
        if len(qsa)!=12 or pool.qsa_compressed_fp8_k_buffer_pool:raise ValueError('Expected BF16 QSA index pages')
        rows=full[0].shape[0]
        qsa=[t.reshape(rows,-1) for t in qsa]
        if any(t.dtype!=torch.bfloat16 or t.shape[1]!=2048 for t in qsa):raise ValueError('QSA page geometry')
        log.info('QWEN_PD_CODEC_LAYOUT rank=%d tp=%d main=%s qsa=%s',
                 rank, tp_size, [tuple(t.shape) for t in full[:2]], tuple(qsa[0].shape))
        levels=levels_for_head(layers,kv_head_for_rank(rank,tp_size))
        self.codec=StorageCodec([(torch.uint8,full,True),(torch.bfloat16,qsa,False)],runtime.stream,rank,tp_size)
        levels=self.codec.levels
        self.codec_wire=torch.empty((32,CAPACITY),device=runtime.device,dtype=torch.uint8)
        self.codec.bind(self.codec_wire)
        self.restore_wire=torch.empty((self.max_pages,CAPACITY),device=runtime.device,dtype=torch.uint8)
        runtime.wire=torch.empty(self.max_pages*CAPACITY,device=runtime.device,dtype=torch.uint8)
        self.host=torch.empty((self.max_pages,2),dtype=torch.int64,pin_memory=True)
        self.desc=mapped_pointer(self.host)
        self.values=(C.c_int64*(self.max_pages*2)).from_address(self.host.data_ptr())
        self.lib=C.CDLL(str(Path(os.environ['KVSERVE_DCU_NATIVE_DIR'])/('libpd-packet-copy-bulk.so' if os.environ.get('KVSERVE_PD_BULK_ENCODE')=='1' or self.max_pages==512 else 'libpd-packet-copy.so')))
        self.copy=bind(self.lib,'pd_copy_packets',[P,P,P,I,I,I,I,P])
        self.profile=[FORMAT,layers,levels,self.max_pages,CAPACITY]
        self.rows=rows
        self.bulk=None
        if os.environ.get('KVSERVE_PD_BULK_ENCODE')=='1':
            from pd_bulk_encoder import BulkEncoder
            self.bulk=BulkEncoder(self.codec,self.max_pages)
        log.info('QWEN_PACKET127_READY layers=12 rank=%d head=%d hadamard=0 qsa=int4 capacity=%d selected153=1 full153=1 restore_graph_max=8192',rank,kv_head_for_rank(rank,tp_size),self.max_pages)
    def encode(self,indices,tokens,trace,room,wire=None):
        frame=self.runtime.wire if wire is None else wire
        rows=indices.tolist() if hasattr(indices,"tolist") else list(indices)
        if tokens!=len(rows)*64 or not 0<len(rows)<=self.max_pages:
            raise ValueError('selected153 P/D requires complete 64-token pages; partial four-page groups are encoded with codec padding')
        begin=time.perf_counter();lengths=[];at=0
        if self.bulk is not None:
            lengths=self.bulk.encode(frame,rows)
            at=sum(lengths)
            log.info('QWEN_BULK_ENCODE room=%d pages=%d graph_waits=1',room,len(rows))
        else:
            for first in range(0,len(rows),32):
                selected=rows[first:first+32]
                self.codec.encode(self.codec_wire,selected)
                sizes=list(self.codec.lengths)
                for i,n in enumerate(sizes):
                    if not 15864<=n<=CAPACITY:raise ValueError('Invalid packet length')
                    self.values[2*(first+i)]=n;self.values[2*(first+i)+1]=at
                    at+=n
                call(self.copy,self.codec_wire.data_ptr(),frame.data_ptr(),self.desc+first*16,len(sizes),CAPACITY,max(sizes),0,self.runtime.stream.cuda_stream)
                lengths.extend(sizes)
            # All packet copies complete before the external RDMA reader starts.
            self.runtime.stream.synchronize()
        checksum=hashlib.sha256(frame[:at].cpu().numpy()).hexdigest() if trace else None
        extra=[tokens,FORMAT,lengths,checksum,0,0,0,0]
        log.info('QWEN_PACKET127_SEND room=%d pages=%d tokens=%d main_raw=%d qsa_raw=%d wire=%d pack_ms=%.3f',room,len(rows),tokens,len(rows)*393216,len(rows)*49152,at,(time.perf_counter()-begin)*1000)
        log.info('QWEN_KV_BYTES room=%d mixhq=mixhq-head-3-2-v1 format=%s hadamard=0 qsa=int4',room,FORMAT)
        return at,True,extra
    def restore(self,indices,size,extra,room,*,wire=None):
        frame=self.runtime.wire if wire is None else wire
        tokens,version,lengths,checksum,*reserved=extra
        rows=indices.tolist() if hasattr(indices,"tolist") else list(indices)
        if version!=FORMAT or tokens!=len(rows)*64 or len(rows)!=len(lengths) or not 0<len(rows)<=self.max_pages:
            raise ValueError('Packet127 P/D header mismatch')
        if any(type(n)!=int or not 15864<=n<=CAPACITY for n in lengths) or sum(lengths)!=size or not 0<size<=frame.numel():
            raise ValueError('Packet127 P/D lengths')
        if checksum is not None and hashlib.sha256(frame[:size].cpu().numpy()).hexdigest()!=checksum:raise ValueError('Packet127 wire checksum')
        begin=time.perf_counter();at=0
        for i,n in enumerate(lengths):self.values[2*i]=n;self.values[2*i+1]=at;at+=n
        call(self.copy,frame.data_ptr(),self.restore_wire.data_ptr(),self.desc,len(rows),CAPACITY,max(lengths),1,self.runtime.stream.cuda_stream)
        completion=self.codec.restore(self.restore_wire,[(i*CAPACITY,row) for i,row in enumerate(rows)])
        completion.synchronize()
        if not self.codec._async_controls:raise RuntimeError('Native restore graph did not execute')
        log.info('QWEN_FULL153_RESTORE room=%d pages=%d native_graph=1',room,len(rows))
        log.info('QWEN_PACKET127_RESTORE room=%d pages=%d tokens=%d wire=%d unpack_ms=%.3f',room,len(rows),tokens,size,(time.perf_counter()-begin)*1000)

from pd_prefix_reuse import install as install_prefix_reuse
install_prefix_reuse(PacketFrames)
