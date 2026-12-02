SCENARIOS=('pd','ssd_l3','hbm_cpu_offload')
def get_profile(scene):
    if scene not in SCENARIOS:raise ValueError(scene)
    return dict(scene=scene,adapter='pd_fp8' if scene=='pd' else 'store_bf16_lc67',kv_dtype='fp8_e5m2' if scene=='pd' else 'bfloat16',storage='mooncake_rdma_peer' if scene=='pd' else 'native_mooncake_ssd' if scene=='ssd_l3' else 'bounded_pinned_cpu',prefill_graph=False,decode_graph=True,accuracy_verified=False)
