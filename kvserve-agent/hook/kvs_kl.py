from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_ref_topk(
    logits: torch.Tensor, k: int = 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (topk_ids [N, k] int32, topk_probs [N, k] fp32, tail_prob [N] fp32)."""
    with torch.no_grad():
        logp = F.log_softmax(logits.float(), dim=-1)
        topk_logp, topk_ids = torch.topk(logp, k=min(k, logp.shape[-1]), dim=-1)
        topk_p = topk_logp.exp()
        tail_p = (1.0 - topk_p.sum(dim=-1)).clamp_min(1e-12)
    return topk_ids.to(torch.int32).cpu(), topk_p.to(torch.float32).cpu(), tail_p.cpu()


def topk_ghost_kl(
    cand_logits: torch.Tensor,
    ref_ids: torch.Tensor,
    ref_probs: torch.Tensor,
    ref_tail: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """QDA Eq. (6) per-position KL estimate (lower bound on full-vocab KL)."""
    with torch.no_grad():
        logp_x = F.log_softmax(cand_logits.float(), dim=-1)
        idx = ref_ids.to(cand_logits.device, dtype=torch.long)
        p_m = ref_probs.to(cand_logits.device, dtype=torch.float32).clamp_min(eps)
        p_bar_m = ref_tail.to(cand_logits.device, dtype=torch.float32).clamp_min(eps)
        logp_x_k = logp_x.gather(dim=-1, index=idx)
        p_x_k = logp_x_k.exp()
        p_bar_x = (1.0 - p_x_k.sum(dim=-1)).clamp_min(eps)
        head_kl = (p_m * (p_m.log() - logp_x_k)).sum(dim=-1)
        tail_kl = p_bar_m * (p_bar_m.log() - p_bar_x.log())
        return (head_kl + tail_kl).clamp_min(0.0)
