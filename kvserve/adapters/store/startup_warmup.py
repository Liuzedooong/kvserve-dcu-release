"""Warm registered fixed-profile kernels without modifying any model page/state."""
import torch,os
from hbm_runtime_control import set_encode_groups,set_restore_tile
from direct_int4_restore import DirectInt4Restore,_decode_direct
from composed_arena import ComposedArena

def warm_runtime(encoders,decoders,wires):
    for name,encoder in encoders.items():
        arena=torch.empty(encoder.payload_bytes,dtype=torch.uint8,device=encoder.stream.device)
        original_groups=getattr(encoder,'groups',None)
        variants=(2,4,8) if original_groups is not None and os.environ.get('KVSERVE_HBM_RUNTIME_CONFIG')=='1' else (original_groups,)
        for groups in variants:
            if groups is not None:set_encode_groups(encoder,groups)
            encoder.encode(arena,[(0,0)]).synchronize()
        if original_groups is not None:set_encode_groups(encoder,original_groups)
    for name,decoder in decoders.items():
        stream=decoder.stream
        stream.synchronize()
        if isinstance(decoder,DirectInt4Restore):
            selections=[(decoder.cpu_metadata,decoder.first_parts,decoder.work_tiles)]
            if decoder.layer_metadata:
                first_layer=next(iter(decoder.layer_metadata));meta,first,work=decoder.layer_metadata[first_layer]
                selections.append((meta.cpu().tolist(),first,work))
            for window in getattr(decoder,'warm_layer_windows',[]):
                if window:
                    key=window[0] if len(window)==1 else window
                    meta,first,work=decoder.layer_metadata[key]
                    selections.append((meta.cpu().tolist(),first,work))
            original_tile=decoder.tile
            tiles=(256,512,1024) if os.environ.get('KVSERVE_HBM_RUNTIME_CONFIG')=='1' else (original_tile,)
            for metadata,first,_ in selections:
                private=[torch.empty(m[2],dtype=torch.float32 if m[5]==2 else torch.bfloat16,device=stream.device) for m in metadata]
                safe=[[t.data_ptr(),m[1],*m[2:]] for t,m in zip(private,metadata)]
                with torch.cuda.stream(stream):
                    gpu=torch.tensor(safe,dtype=torch.int64,device=stream.device)
                    pairs=torch.tensor([[0,0]],dtype=torch.int64,device=stream.device)
                for tile in tiles:
                    set_restore_tile(decoder,tile)
                    work=first*decoder.first_tiles+(len(metadata)-first)*decoder.second_tiles
                    with torch.cuda.stream(stream):
                        _decode_direct[(work,1)](wires[name],gpu,pairs,first,decoder.first_tiles,decoder.second_tiles,TILE=decoder.tile,num_warps=4)
                    stream.synchronize()
            set_restore_tile(decoder,original_tile)
        elif isinstance(decoder,ComposedArena):
            c=decoder.codec
            with torch.cuda.stream(stream):
                original=c.bases.clone();qsa_original=c.fused.qsa.clone()
                private=[torch.zeros(16384,dtype=torch.bfloat16,device=stream.device) for _ in range(24)]
                qsa=[torch.zeros(2048,dtype=torch.bfloat16,device=stream.device) for _ in range(12)]
                c.bases.copy_(torch.tensor([t.data_ptr() for t in private],dtype=torch.int64,device=stream.device))
                c.fused.qsa.copy_(torch.tensor([t.data_ptr() for t in qsa],dtype=torch.int64,device=stream.device))
            try:
                decoder.encode(wires[name],[(0,0)]).synchronize()
                decoder.restore(wires[name],[(0,0)]).synchronize()
                pairs=decoder.upload_pairs([(0,0)])
                for layer in decoder.layers:decoder.launch_pairs(wires[name],pairs,1,layer)
                stream.synchronize()
            finally:
                with torch.cuda.stream(stream):c.bases.copy_(original);c.fused.qsa.copy_(qsa_original)
                stream.synchronize()
