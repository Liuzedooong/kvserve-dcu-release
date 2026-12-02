"""Decode the existing mixed INT4 packets directly from an HBM byte arena.

No wire-format changes. FULL+QSA and FP32 temporal+BF16 conv use one launch
per group. All offsets remain int64, including arenas larger than 2 GiB.
"""
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _decode_direct(arena, metadata, pairs, FIRST_PARTS:tl.constexpr,
                   FIRST_TILES:tl.constexpr, SECOND_TILES:tl.constexpr, TILE:tl.constexpr):
    work=tl.program_id(0)
    first=work<FIRST_PARTS*FIRST_TILES
    part=tl.where(first,work//FIRST_TILES,FIRST_PARTS+(work-FIRST_PARTS*FIRST_TILES)//SECOND_TILES)
    tile=tl.where(first,work%FIRST_TILES,(work-FIRST_PARTS*FIRST_TILES)%SECOND_TILES)
    entry=tl.program_id(1)
    m=metadata+part*6
    base=tl.load(m+0)
    stride=tl.load(m+1)
    length=tl.load(m+2)
    code_offset=tl.load(m+3)
    scale_offset=tl.load(m+4)
    mode=tl.load(m+5)
    if tile*(2*TILE)<length:
        source=tl.load(pairs+entry*2).to(tl.int64)
        row=tl.load(pairs+entry*2+1).to(tl.int64)
        packet=arena.to(tl.int64)+source
        address=base+row*stride
        out_index=tile*(2*TILE)+tl.arange(0,2*TILE)
        if mode==0:
            raw_values=tl.load((packet+code_offset).to(tl.pointer_type(tl.bfloat16))+out_index,
                           mask=out_index<length,other=0)
            tl.store(address.to(tl.pointer_type(tl.bfloat16))+out_index,raw_values,mask=(out_index<length)&(row>=0))
        else:
            byte=tile*TILE+tl.arange(0,TILE)
            packed=tl.load((packet+code_offset).to(tl.pointer_type(tl.uint8))+byte,
                           mask=byte<length//2,other=0).to(tl.int32)
            scale=tl.load((packet+scale_offset).to(tl.pointer_type(tl.float32))+byte//64,
                          mask=byte<length//2,other=0)
            low=((packed&15)-8).to(tl.float32)*scale
            high=((packed>>4)-8).to(tl.float32)*scale
            values=tl.interleave(low,high)
            if mode==2:
                tl.store(address.to(tl.pointer_type(tl.float32))+out_index,values,mask=(out_index<length)&(row>=0))
            else:
                tl.store(address.to(tl.pointer_type(tl.bfloat16))+out_index,values,mask=(out_index<length)&(row>=0))


class DirectInt4Restore:
    def __init__(self,codec,stream,kind):
        self.stream=stream;self.kind=kind;self.payload_bytes=codec.payload_bytes
        metadata=[];tensors=[]
        native=codec.native
        offset=0 if kind=='kv' else codec.other_bytes
        code=scale=0
        for t in native.tensors:
            n=t[0].numel()
            metadata.append([t.data_ptr(),t.stride(0)*t.element_size(),n,
                offset+code,offset+native.raw_bytes//4+scale,1])
            tensors.append(t);code+=n//2;scale+=n//128*4
        for dtype,parts,quant,lengths,meta in codec.other.groups:
            codes=meta[3].cpu().tolist();scales=meta[4].cpu().tolist()
            if dtype not in (torch.bfloat16,torch.float32) or (not quant and dtype!=torch.bfloat16):
                raise ValueError('Direct INT4 supports the validated BF16/FP32 hybrid components only')
            for i,t in enumerate(parts):
                metadata.append([t.data_ptr(),t.stride(0)*t.element_size(),t[0].numel(),
                                 codes[i],scales[i],2 if quant and dtype==torch.float32 else 1 if quant else 0])
                tensors.append(t)
        other=[t for _,parts,_,_,_ in codec.other.groups for t in parts]
        if len(codec.other.groups)!=1 or len({t[0].numel() for t in other})!=1:
            raise ValueError('Unexpected hybrid component work geometry')
        self.tile=int(__import__('os').environ.get('KVSERVE_RESTORE_TILE','1024'))
        if self.tile not in (256,512,1024):raise ValueError('Restore tile must be 256,512,1024')
        self.first_parts=len(native.tensors)
        self.first_tiles=triton.cdiv(native.tensors[0][0].numel(),2*self.tile)
        self.second_tiles=triton.cdiv(other[0][0].numel(),2*self.tile)
        self.work_tiles=self.first_parts*self.first_tiles+len(other)*self.second_tiles
        self.rows=min(t.shape[0] for t in tensors)
        self.maximum=max(t[0].numel() for t in tensors)
        self.parts=len(metadata)
        with torch.cuda.stream(stream):
            self.metadata=torch.tensor(metadata,dtype=torch.int64,device=stream.device)
            self.device_pair_ring=[torch.empty((8192,2),dtype=torch.int64,device=stream.device) for _ in range(2)]
        self.host_pair_ring=[torch.empty((8192,2),dtype=torch.int64,pin_memory=True) for _ in range(2)]
        self.copy_events=[torch.cuda.Event(),torch.cuda.Event()]
        self.ring_pending=[False,False];self.cursor=0;self.calls=0
        self.cpu_metadata=metadata;self.layer_metadata={}
        self.layer_cpu_metadata={}

    def upload_pairs(self,batch):
        at=self.cursor%2;self.cursor+=1
        if self.ring_pending[at]:self.copy_events[at].synchronize()
        host=self.host_pair_ring[at];device=self.device_pair_ring[at]
        np.copyto(host[:len(batch)].numpy(),np.asarray(batch,dtype=np.int64))
        with torch.cuda.stream(self.stream):
            device[:len(batch)].copy_(host[:len(batch)],non_blocking=True)
            self.copy_events[at].record(self.stream)
        self.ring_pending[at]=True
        return device

    def configure_layers(self,layer_ids):
        layers=len(layer_ids)
        if self.first_parts%layers or (self.parts-self.first_parts)%layers:raise ValueError('Layer metadata coverage mismatch')
        a=self.first_parts//layers;b=(self.parts-self.first_parts)//layers
        for ordinal,layer in enumerate(layer_ids):
            native_indices=([ordinal+j*layers for j in range(a)] if self.kind=='state' else list(range(ordinal*a,(ordinal+1)*a)))
            selected=[self.cpu_metadata[i] for i in native_indices]+self.cpu_metadata[self.first_parts+ordinal*b:self.first_parts+(ordinal+1)*b]
            with torch.cuda.stream(self.stream):meta=torch.tensor(selected,dtype=torch.int64,device=self.stream.device)
            self.layer_metadata[layer]=(meta,a,a*self.first_tiles+b*self.second_tiles)
            self.layer_cpu_metadata[layer]=selected

    def prepare_gpu(self,arena,offsets,rows,positions=None):
        from device_pairs import upload_device_pairs
        if rows.limit>self.rows:raise ValueError('Device row capability exceeds registered model pool')
        if any(type(o)!=int or o<0 or o%4 or o+self.payload_bytes>arena.numel() for o in offsets):raise ValueError('Invalid storage offsets')
        if positions is None:positions=list(range(len(offsets)))
        return upload_device_pairs(self,list(zip(offsets,positions)),rows,1)

    def configure_windows(self):
        # Register static layer windows before workspace budget accounting.
        for width in (4,8,12,16,24,48):
            for first in range(0,48,width):
                layers=tuple(layer for layer in range(first,min(first+width,48)) if layer in self.layer_cpu_metadata)
                if not layers:continue
                a=self.layer_metadata[layers[0]][1]
                selected=[row for layer in layers for row in self.layer_cpu_metadata[layer][:a]]
                selected += [row for layer in layers for row in self.layer_cpu_metadata[layer][a:]]
                b=len(selected)-a*len(layers)
                with torch.cuda.stream(self.stream):meta=torch.tensor(selected,dtype=torch.int64,device=self.stream.device)
                self.layer_metadata[layers]=(meta,a*len(layers),a*len(layers)*self.first_tiles+b*self.second_tiles)

    def launch_pairs(self,arena,pairs,count,layer=None):
        if layer is None:meta,first,work=self.metadata,self.first_parts,self.work_tiles
        else:meta,first,work=self.layer_metadata[layer]
        with torch.cuda.stream(self.stream):
            _decode_direct[(work,count)](arena,meta,pairs,first,self.first_tiles,self.second_tiles,TILE=self.tile,num_warps=4)
        self.calls+=1

    def validate(self,arena,entries):
        if arena.dtype!=torch.uint8 or not arena.is_cuda or not arena.is_contiguous():
            raise ValueError('Direct restore requires a contiguous GPU byte arena')
        unique={}
        for source,row in entries:
            if (type(source)!=int or type(row)!=int or source<0 or source%4
                    or source+self.payload_bytes>arena.numel() or not 0<=row<self.rows):
                raise ValueError('Direct restore offset/registered target is invalid')
            if row in unique and unique[row]!=source:raise ValueError('Conflicting direct restore targets')
            unique[row]=source
        return [(source,row) for row,source in unique.items()]

    def restore(self,arena,entries):
        entries=self.validate(arena,entries)
        for first in range(0,len(entries),8192):
            batch=entries[first:first+8192]
            pairs=self.upload_pairs(batch)
            self.launch_pairs(arena,pairs,len(batch))
        event=torch.cuda.Event();event.record(self.stream)
        return event
