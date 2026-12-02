"""Validate complete token pages on GPU; transfer only page rows + state slots."""
import torch
import triton
import triton.language as tl

@triton.jit
def _page_rows(indices,out,PAGES:tl.constexpr,ROW_COUNT:tl.constexpr):
    page=tl.program_id(0);lane=tl.arange(0,64)
    start=tl.load(indices+page*64).to(tl.int64)
    values=tl.load(indices+page*64+lane).to(tl.int64)
    bad=(start<0)|(start%64!=0)|(start//64>=ROW_COUNT)|(tl.sum((values!=start+lane).to(tl.int32),0)>0)
    if bad:tl.atomic_max(out,1)
    tl.store(out+1+page,start//64)

def compact_plan(items,full_entry,workspaces):
    full=[];states=[];fl=[];sl=[];seen=set()
    for rid,kv,state in items:
        if rid in seen:raise ValueError('Duplicate request in compact plan')
        seen.add(rid)
        if kv is not None:
            x=kv.device_indices
            if x.dtype not in (torch.int32,torch.int64) or x.numel()!=len(kv.keys)*64:raise ValueError('Invalid complete FULL pages')
            full.append(x.flatten());fl.append((rid,len(kv.keys)))
        if state is not None:
            x=state.device_indices
            if len(state.keys)!=1 or x.dtype not in (torch.int32,torch.int64) or not x.numel():raise ValueError('Invalid recurrent checkpoint')
            states.append(x.flatten());sl.append((rid,x.numel()))
    parts=full+states
    if not parts or any(not x.is_cuda for x in parts):return None
    if len({(x.device,x.dtype) for x in full})>1 or len({(x.device,x.dtype) for x in states})>1:raise ValueError('Mixed source index types/devices')
    device=parts[0].device
    if any(x.device!=device for x in parts):raise ValueError('Mixed index devices')
    pages=sum(n for _,n in fl);slots=sum(n for _,n in sl);count=1+pages+slots
    gpu=workspaces['rows_gpu'];host=workspaces['rows_host']
    if count>gpu.numel() or count>host.numel():raise ValueError('Compact index workspace exceeded')
    gpu[:1].zero_()
    if full:
        joined=workspaces['full'][:sum(x.numel() for x in full)]
        if joined.numel()!=sum(x.numel() for x in full):raise ValueError('FULL workspace exceeded')
        torch.cat(full,out=joined)
        _page_rows[(pages,)](joined,gpu,pages,full_entry._row_count,num_warps=1)
    offset=1+pages
    for x in states:
        gpu[offset:offset+x.numel()].copy_(x);offset+=x.numel()
    host[:count].copy_(gpu[:count],non_blocking=True)
    done=torch.cuda.Event();done.record(torch.cuda.current_stream(device));done.synchronize()
    values=host[:count].tolist()
    if values[0]:raise ValueError('FULL pages are out of range, misaligned, or noncontiguous')
    fr={};sr={};at=1
    for rid,n in fl:fr[rid]=tuple(values[at:at+n]);at+=n
    for rid,n in sl:sr[rid]=tuple(values[at:at+n]);at+=n
    from index_plan import BatchIndexPlan
    return BatchIndexPlan(fr,sr,int(bool(full)),int(bool(states)))
