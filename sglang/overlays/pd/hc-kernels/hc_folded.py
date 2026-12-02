import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from sglang.srt.layers.hc_recompute import _gate_logits, weighted


def fold_down_weight(weight, norm):
    folded = (weight.float() * (1.0 + norm.flatten().float())).to(weight.dtype)
    return folded.view(352,4,2560).permute(1,0,2).contiguous()


@triton.jit
def _folded_sum(parts, inv_rms, result, count: tl.constexpr, block: tl.constexpr):
    idx=tl.program_id(0)*block+tl.arange(0,block)
    row=idx//352
    value=tl.full((block,),0.0,tl.float32)
    for branch in tl.static_range(4):
        partial=tl.load(parts+branch*count+idx,idx<count,0).to(tl.float32)
        sigma=tl.load(inv_rms + row*4+branch, idx<count,0)
        value+=partial*sigma
    tl.store(result+idx,value,idx<count)


def project_folded(residual, inv_rms, folded, mode):
    rows=residual.shape[0]
    x=residual.view(rows,4,2560).transpose(0,1)
    if mode=="strided_bmm_fp32":
        pieces=torch.bmm(x,folded.transpose(1,2),out_dtype=torch.float32)
    elif mode=="strided_bmm_bf16":
        pieces=torch.bmm(x,folded.transpose(1,2))
    elif mode=="four_mm_fp32":
        pieces=torch.empty((4,rows,352),device=residual.device,dtype=torch.float32)
        for branch in range(4):
            torch.mm(x[branch],folded[branch].T,out=pieces[branch],out_dtype=torch.float32)
    elif mode=="four_mm_bf16":
        pieces=residual.new_empty((4,rows,352))
        for branch in range(4):
            torch.mm(x[branch],folded[branch].T,out=pieces[branch])
    else:
        raise ValueError(mode)
    result=residual.new_empty((rows,352))
    _folded_sum[(triton.cdiv(result.numel(),512),)](pieces,inv_rms,result,result.numel(),512,num_warps=4)
    return result


def mix_folded(residual, inv_rms, norm, folded, w_up, config):
    projection=project_folded(residual,inv_rms,folded,config)
    out=residual.new_empty((residual.size(0),2560))
    return weighted(residual,inv_rms,norm,_gate_logits(projection,w_up),out,True),projection

