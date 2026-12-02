"""Compile the configured QSA decode variants before the service is ready.

This compiles vendor factories only. It never calls a generated kernel and
never supplies, allocates, or changes a model KV/state destination. The cost
is explicit in the startup record rather than an unpredictable first request.
"""
import json
import logging
import os
import time
from pathlib import Path

logger=logging.getLogger(__name__)
_completed=False


def variant_plan(*, max_batch, max_length, heads, head_dim, page_size,
                 cu_count, get_config, suffix_splits):
    if min(max_batch,max_length,heads,head_dim,page_size,cu_count)<=0:
        raise ValueError('Finite positive QSA geometry is required')
    variants={}
    # Enumerate every possible allocated page-table width in this deployment,
    # rather than using the lengths or arrival order of the benchmark trace.
    for pages in range(1,(max_length+page_size-1)//page_size+1):
        length=pages*page_size
        for batch in range(1,max_batch+1):
            c=get_config(batch,length,cu_count,num_heads=heads)
            family='persistent' if c.use_persistent else 'ordinary'
            kw=dict(heads=heads,head_dim=head_dim,page_size=page_size,
                    group_size=c.group_size,num_stages=c.num_stages,use_async=c.use_async)
            kw['persistent_splits' if c.use_persistent else 'groups_per_cta']=(
                c.persistent_splits if c.use_persistent else c.groups_per_cta)
            variants[(family,tuple(sorted(kw.items())))]=(family,kw)
            splits=suffix_splits(batch,length)
            mask=dict(steady_phases=16 if splits==1 and length>=64*1024 else 1,
                      suffix_splits=splits,reverse_suffix=length>8*1024)
            variants[('mask',tuple(sorted(mask.items())))]=('mask',mask)
    return list(variants.values())


def precompile_qsa(ctx):
    global _completed
    if _completed or os.environ.get('KVSERVE_QSA_PRECOMPILE','0')!='1':return
    started=time.monotonic_ns()
    import torch
    from boltops.mqa_logits.tilelang._dispatch import resolve
    from boltops.utility.arch_info import get_device_info
    pool=ctx.params.token_to_kv_pool_allocator.get_kvcache()
    config=ctx.model_config.hf_text_config
    device=pool.full_kv_pool.k_buffer[0].device
    torch.cuda.set_device(device)
    heads=int(config.indexer_n_heads);dim=int(pool.qsa_index_head_dim)
    page=int(pool.qsa_compressed_page_size);ratio=int(pool.qsa_compress_ratio)
    if heads!=4 or dim!=128 or pool.qsa_index_kv_heads!=1:
        raise ValueError('This compile-only hook requires the inspected Qwen BF16 QSA geometry')
    if os.environ.get('SGLANG_QSA_INDEXER_FP8_DECODE','0')!='0':
        raise ValueError('BF16 QSA precompile must not be used for FP8 dispatch')
    fn=resolve('qsa_mqa_decode',device)
    ns=fn.__globals__
    decode=ns.get('tilelang_qsa_mqa_decode',fn)
    ns=decode.__globals__
    factories={'ordinary':ns['_tilelang_qsa_mqa_decode_kernel'],
               'persistent':ns['_tilelang_qsa_mqa_decode_persistent_kernel'],
               'mask':ns['_tilelang_qsa_mqa_decode_mask_kernel']}
    info=get_device_info(device)
    maximum=(int(ctx.server_args.context_length)+ratio-1)//ratio
    max_batch=int(ctx.server_args.max_running_requests)
    plan=variant_plan(max_batch=max_batch,max_length=maximum,heads=heads,head_dim=dim,
                      page_size=page,cu_count=info.cu_count,
                      get_config=ns['resolve_get_config'](info.arch),
                      suffix_splits=ns['_get_decode_suffix_splits'])
    if len(plan)>64:raise ValueError('Unexpectedly large QSA startup specialization set')
    for family,kwargs in plan:
        # Construct/compile the callable. Deliberately no second (...) launch.
        factories[family](**kwargs)
    elapsed=(time.monotonic_ns()-started)/1e9
    rank=torch.distributed.get_rank()
    record=dict(rank=rank,arch=info.arch,heads=heads,head_dim=dim,page_size=page,
                max_batch=max_batch,max_compressed_length=maximum,
                elapsed_s=elapsed,variants=plan,compile_only=True,
                generated_kernel_launches=0,model_tensor_writes=0)
    Path(f'/tmp/qwen38-qsa-init-rank{rank}.json').write_text(json.dumps(record,indent=2))
    logger.info('KVSERVE_QSA_PRECOMPILE_DONE rank=%s variants=%s elapsed_s=%.3f compile_only=True',
                rank,len(plan),elapsed)
    _completed=True
