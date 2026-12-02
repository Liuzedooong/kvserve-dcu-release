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

