"""Byte-compatible paged Hadamard/MixHQ15/BitPack4 fusion, without BF16 scratch."""
import torch
import triton
import triton.language as tl


@triton.jit
def _had128(x):
    lane=tl.arange(0,256)
    for step in tl.static_range(0,7):
        other=tl.gather(x,lane^(1<<step),axis=0)
        x=tl.where((lane&(1<<step))==0,x+other,other-x).to(tl.bfloat16).to(tl.float32)
    return (x*0.08838834764831845).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _encode_mix(bases,qsa,wire,rows,header,STRIDE:tl.constexpr,FRAME:tl.constexpr,META:tl.constexpr,CORE:tl.constexpr,HAD:tl.constexpr,ARENA:tl.constexpr=False):
    token_row=tl.program_id(0);slot=tl.program_id(1)
    if ARENA:
        row=tl.load(rows+slot*2).to(tl.int64);offset=tl.load(rows+slot*2+1).to(tl.int64)
    else:
        row=tl.load(rows+slot).to(tl.int64);offset=slot.to(tl.int64)*STRIDE
    dim=tl.arange(0,256);packet=wire+offset
    if token_row>=1536:
        work=token_row-1536;part=work//8;tile=work%8
        source=tl.load(qsa+part)+row*4096
        target=packet+CORE+part*4096
        values=tl.load(source.to(tl.pointer_type(tl.bfloat16))+tile*256+dim)
        tl.store(target.to(tl.pointer_type(tl.bfloat16))+tile*256+dim,values)
    else:
        layer=token_row//128;part=token_row%128//64;token=token_row%64
        base=tl.load(bases+layer*2+part)+row*32768
        physical=tl.where(part==0,token*256+dim,dim*64+token)
        x=tl.load(base.to(tl.pointer_type(tl.bfloat16))+physical).to(tl.float32)
        if HAD:x=_had128(x)
        lo=tl.min(x,0);hi=tl.max(x,0)
        span=tl.maximum((hi-lo).to(tl.bfloat16).to(tl.float32),0.000010013580322265625)
        scale=(span/14.).to(tl.bfloat16).to(tl.float32)
        difference=(x-lo).to(tl.bfloat16).to(tl.float32)
        ratio=(difference/scale).to(tl.bfloat16).to(tl.float32)
        lower=tl.floor(ratio);fraction=ratio-lower
        q=lower+tl.where((fraction>.5)|((fraction==.5)&((lower.to(tl.int32)&1)!=0)),1.,0.)
        q=tl.minimum(15,tl.maximum(0,q)).to(tl.int32)
        low,high=tl.split(tl.reshape(q,(128,2)))
        tl.store(packet+80+token_row*128+tl.arange(0,128),(low|(high<<4)).to(tl.uint8))
        tl.store((packet+64+FRAME).to(tl.pointer_type(tl.bfloat16))+token_row,lo)
        tl.store((packet+64+FRAME+META).to(tl.pointer_type(tl.bfloat16))+token_row,scale)
        if token_row==0:
            h=tl.arange(0,128);v=tl.load(header+h,mask=h<80,other=0)
            tl.store(packet+h,v,mask=h<80)


@triton.jit
def _decode_mix(bases,qsa,wire,pairs,STRIDE:tl.constexpr,FRAME:tl.constexpr,META:tl.constexpr,CORE:tl.constexpr,HAD:tl.constexpr,ARENA:tl.constexpr=False,LAYER:tl.constexpr=-1):
    token_row=tl.program_id(0);entry=tl.program_id(1)
    slot=tl.load(pairs+entry*2).to(tl.int64);row=tl.load(pairs+entry*2+1).to(tl.int64)
    if LAYER>=0:token_row=tl.where(token_row<128,LAYER*128+token_row,1536+LAYER*8+token_row-128)
    dim=tl.arange(0,256)
    if ARENA:packet=wire+slot
    else:packet=wire+slot*STRIDE
    if token_row>=1536:
        work=token_row-1536;part=work//8;tile=work%8
        source=packet+CORE+part*4096;target=tl.load(qsa+part)+row*4096
        values=tl.load(source.to(tl.pointer_type(tl.bfloat16))+tile*256+dim)
        tl.store(target.to(tl.pointer_type(tl.bfloat16))+tile*256+dim,values,mask=row>=0)
    else:
        packed=tl.load(packet+80+token_row*128+dim//2).to(tl.int32)
        q=tl.where((dim&1)==0,packed&15,packed>>4).to(tl.float32)
        lo=tl.load((packet+64+FRAME).to(tl.pointer_type(tl.bfloat16))+token_row).to(tl.float32)
        scale=tl.load((packet+64+FRAME+META).to(tl.pointer_type(tl.bfloat16))+token_row).to(tl.float32)
        x=((q*scale).to(tl.bfloat16).to(tl.float32)+lo).to(tl.bfloat16).to(tl.float32)
        if HAD:x=_had128(x)
        layer=token_row//128;part=token_row%128//64;token=token_row%64
        base=tl.load(bases+layer*2+part)+row*32768
        physical=tl.where(part==0,token*256+dim,dim*64+token)
        tl.store(base.to(tl.pointer_type(tl.bfloat16))+physical,x,mask=row>=0)


class FusedComposed:
    def __init__(self,owner):
        self.owner=owner;self.stream=owner.stream
        with torch.cuda.stream(self.stream):
            self.header=torch.tensor(list(owner.header_bytes+owner.expected_p1_header),dtype=torch.uint8,device=self.stream.device)
            qsa_parts=[t for _,ts,_,_,_ in owner.other.groups for t in ts]
            if len(qsa_parts)!=12 or any(t[0].nbytes!=4096 for t in qsa_parts):raise ValueError('Unexpected QSA geometry')
            self.qsa=torch.tensor([t.data_ptr() for t in qsa_parts],dtype=torch.int64,device=self.stream.device)
        self.rows=torch.empty(8,dtype=torch.int64,device=self.stream.device)
        self.pairs=torch.empty((8192,2),dtype=torch.int64,device=self.stream.device)
        self.host_rows=[torch.empty(8,dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self.host_pairs=[torch.empty((8192,2),dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self.events=[torch.cuda.Event(),torch.cuda.Event()];self.pending=[False,False];self.cursor=0
        self.encode_graphs={};self.decode_graphs={}

    def _encode_kernel(self,wire,count):
        o=self.owner
        _encode_mix[(1632,count)](o.bases,self.qsa,wire,self.rows,self.header,o.payload_bytes,o.frame_bytes,o.meta_bytes,o.core_bytes,o.hadamard,num_warps=4,enable_fp_fusion=False)

    def _decode_kernel(self,wire,count):
        o=self.owner
        _decode_mix[(1632,count)](o.bases,self.qsa,wire,self.pairs,o.payload_bytes,o.frame_bytes,o.meta_bytes,o.core_bytes,o.hadamard,num_warps=4,enable_fp_fusion=False)

    def prepare_graphs(self,wire):
        """Startup only. Warm/capture into private row-zero pages, never model storage."""
        if __import__('os').environ.get('KVSERVE_COMPOSED_GRAPHS','0')!='1':return
        o=self.owner
        with torch.cuda.stream(self.stream):
            original=o.bases.clone();qsa_original=self.qsa.clone()
            private=[torch.zeros(16384,dtype=torch.bfloat16,device=self.stream.device) for _ in range(24)]
            private_qsa=[torch.zeros(2048,dtype=torch.bfloat16,device=self.stream.device) for _ in range(12)]
            o.bases.copy_(torch.tensor([t.data_ptr() for t in private],dtype=torch.int64,device=self.stream.device))
            self.qsa.copy_(torch.tensor([t.data_ptr() for t in private_qsa],dtype=torch.int64,device=self.stream.device))
            self.rows.zero_();self.pairs.zero_()
        try:
            for count in range(1,9):
                with torch.cuda.stream(self.stream):self._encode_kernel(wire,count);self._decode_kernel(wire,count)
                self.stream.synchronize()
                a=torch.cuda.CUDAGraph();b=torch.cuda.CUDAGraph()
                with torch.cuda.graph(a,stream=self.stream,capture_error_mode='thread_local'):self._encode_kernel(wire,count)
                with torch.cuda.graph(b,stream=self.stream,capture_error_mode='thread_local'):self._decode_kernel(wire,count)
                self.encode_graphs[count]=a;self.decode_graphs[count]=b
        finally:
            self.stream.synchronize()
            with torch.cuda.stream(self.stream):o.bases.copy_(original);self.qsa.copy_(qsa_original)
            self.stream.synchronize()
    def _host(self,values,decode):
        at=self.cursor%2;self.cursor+=1
        if self.pending[at]:self.events[at].synchronize()
        host=(self.host_pairs if decode else self.host_rows)[at]
        host[:len(values)].numpy()[:]=values
        return at,host
    def encode(self,wire,rows):
        o=self.owner;at,h=self._host(rows,False)
        with torch.cuda.stream(self.stream):
            self.rows[:len(rows)].copy_(h[:len(rows)],non_blocking=True);self.events[at].record(self.stream)
            graph=self.encode_graphs.get(len(rows))
            if graph is None:self._encode_kernel(wire,len(rows))
            else:graph.replay()
        self.pending[at]=True
    def decode(self,wire,entries):
        o=self.owner;at,h=self._host(entries,True)
        with torch.cuda.stream(self.stream):
            self.pairs[:len(entries)].copy_(h[:len(entries)],non_blocking=True);self.events[at].record(self.stream)
            graph=self.decode_graphs.get(len(entries))
            if graph is None:self._decode_kernel(wire,len(entries))
            else:graph.replay()
        self.pending[at]=True
