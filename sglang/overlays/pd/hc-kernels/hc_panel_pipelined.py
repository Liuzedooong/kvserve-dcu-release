import torch

from hc_adjacent import _gated_add_norm
from hc_recompute import _gate_logits, weighted


def panel_hc(y, residual, scores, norm, w_down, w_up, eps, panel_rows, use_stock_epilogue=False):
    rows=residual.shape[0]
    out_residual=torch.empty_like(residual)
    out=residual.new_empty((rows,2560))
    projection=residual.new_empty((rows,352))
    tile=residual.new_empty((panel_rows,10240))
    for start in range(0,rows,panel_rows):
        r=slice(start,start+panel_rows)
        _gated_add_norm[(panel_rows*4,)](
            y[r],residual[r],scores[r],norm,out_residual[r],tile,
            eps,scores.stride(0),4096,num_warps=4,enable_fp_fusion=False,
        )
        if use_stock_epilogue:
            from hc_packed import mix_from_projection
        torch.mm(tile,w_down.T,out=projection[r])
        if use_stock_epilogue:
            out[r].copy_(mix_from_projection(tile,projection[r],w_up,4,2560))
        else:
            weighted(tile,norm,norm,_gate_logits(projection[r],w_up),out[r],False)
    return out_residual,out,projection


from functools import lru_cache


@lru_cache(maxsize=None)
def norm_stream(device):
    return torch.cuda.Stream(device=device)


def pipelined_panel_hc(y, residual, scores, norm, w_down, w_up, eps, panel_rows):
    rows=residual.shape[0]
    out_residual=torch.empty_like(residual)
    out=residual.new_empty((rows,2560))
    projection=residual.new_empty((rows,352))
    tiles=[residual.new_empty((panel_rows,10240)) for _ in range(2)]
    primary=torch.cuda.current_stream(residual.device)
    producer=norm_stream(residual.device)
    producer.wait_stream(primary)
    for t in (y,residual,scores,norm,out_residual,*tiles):
        t.record_stream(producer)
    consumed=[None,None]
    for block,start in enumerate(range(0,rows,panel_rows)):
        r=slice(start,start+panel_rows)
        lane=block%2
        tile=tiles[lane]
        ready=torch.cuda.Event()
        with torch.cuda.stream(producer):
            if consumed[lane] is not None:
                producer.wait_event(consumed[lane])
            _gated_add_norm[(panel_rows*4,)](
                y[r],residual[r],scores[r],norm,out_residual[r],tile,
                eps,scores.stride(0),4096,num_warps=4,enable_fp_fusion=False,
            )
            ready.record(producer)
        primary.wait_event(ready)
        torch.mm(tile,w_down.T,out=projection[r])
        weighted(tile,norm,norm,_gate_logits(projection[r],w_up),out[r],False)
        consumed[lane]=torch.cuda.Event()
        consumed[lane].record(primary)
    return out_residual,out,projection

