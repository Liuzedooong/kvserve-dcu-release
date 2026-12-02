"""Batch-scoped dynamic indices; immutable page bases remain registered on GPU.

Never cache physical destinations across requests or allocator generations.
Every request boundary is checked before concatenation so malformed pages
cannot become valid by joining with the next request.
"""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class BatchIndexPlan:
    full:dict
    state:dict
    full_queries:int
    state_queries:int


def _join(parts,workspace):
    if len(parts)==1:return parts[0]
    if not parts[0].is_cuda:return torch.cat(parts)
    n=sum(p.numel() for p in parts)
    if workspace is None or workspace.device!=parts[0].device or workspace.dtype!=torch.int64 or workspace.numel()<n:
        raise ValueError('GPU index batch exceeds its charged workspace')
    target=workspace[:n]
    torch.cat(parts,out=target)
    return target


def prepare_batch_indices(items,full_entry,workspaces=None):
    workspaces=workspaces or {}
    # Extra launch/event costs exceed copy savings for short batches; keep the cheap path.
    threshold=int(__import__('os').environ.get('KVSERVE_COMPACT_INDEX_MIN_TOKENS','32768'))
    total_tokens=sum(kv.device_indices.numel() for _,kv,_ in items if kv is not None)
    if 'rows_gpu' in workspaces and total_tokens>=threshold:
        from compact_indices import compact_plan
        result=compact_plan(items,full_entry,workspaces)
        if result is not None:return result
    full_parts=[];state_parts=[];full_lengths=[];state_lengths=[]
    full_result={};state_result={};seen=set()
    for rid,kv,state in items:
        if rid in seen:raise ValueError('Duplicate request in index plan')
        seen.add(rid)
        if kv is not None:
            x=kv.device_indices
            if x.dtype not in (torch.int32,torch.int64) or x.numel()!=len(kv.keys)*full_entry.page_size:
                raise ValueError('Request FULL keys/complete token pages disagree')
            full_parts.append(x.flatten());full_lengths.append((rid,len(kv.keys)))
        if state is not None:
            x=state.device_indices
            if len(state.keys)!=1 or x.dtype not in (torch.int32,torch.int64) or not x.numel():
                raise ValueError('Expected one recurrent checkpoint and nonempty integer slots')
            state_parts.append(x.flatten());state_lengths.append((rid,x.numel()))
    if full_parts:
        if len({(x.device,x.dtype) for x in full_parts})!=1:raise ValueError('Mixed FULL index devices/types')
        joined=_join(full_parts,workspaces.get('full'))
        rows=full_entry.prepare_locations(joined)
        at=0
        for rid,n in full_lengths:full_result[rid]=tuple(rows[at:at+n]);at+=n
        if at!=len(rows):raise ValueError('Prepared FULL row count disagrees')
    if state_parts:
        if len({(x.device,x.dtype) for x in state_parts})!=1:raise ValueError('Mixed state index devices/types')
        joined=_join(state_parts,workspaces.get('state'))
        slots=joined.detach().to(device='cpu',dtype=torch.int64).tolist()
        at=0
        for rid,n in state_lengths:state_result[rid]=tuple(slots[at:at+n]);at+=n
    return BatchIndexPlan(full_result,state_result,int(bool(full_parts)),int(bool(state_parts)))
