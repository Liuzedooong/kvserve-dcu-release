"""CPU-only forward stamps during timing; GPU component samples only in explicit post-timing probes."""
from pathlib import Path
import functools,threading,time,json
import torch
from native_l3_linker import NativeL3Linker as Qwen38Linker

TLS=threading.local()

def instrument_method(cls,name,label):
    old=getattr(cls,name)
    @functools.wraps(old)
    def fn(self,*args,**kwargs):
        state=getattr(TLS,'state',None)
        if state is None:return old(self,*args,**kwargs)
        stream=torch.cuda.current_stream()
        a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
        row={'id':len(state['rows']),'parent':state['stack'][-1] if state['stack'] else None,
             'stage':label,'layer':getattr(self,'layer_id',-1),'a':a,'b':b}
        state['rows'].append(row);state['stack'].append(row['id'])
        started=time.monotonic_ns();a.record(stream)
        try:return old(self,*args,**kwargs)
        finally:
            b.record(stream);row['host_ns']=time.monotonic_ns()-started;state['stack'].pop()
    setattr(cls,name,fn)

def install(owner):
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models import qwen4_exp as q4
    from sglang.srt.models import qwen3_5 as q35
    assert not getattr(ModelRunner,'_kvopt_observed',False)
    ModelRunner._kvopt_observed=True
    for name,label in [('_prepare_qwen4_exp_attn','PLE_transform_and_HC_mix'),
                       ('_prepare_qwen4_exp_mlp','TP_reduce_and_HC_mix'),
                       ('_run_qwen4_exp_mlp','MoE'),('_postprocess_qwen4_exp_layer','HC_combine')]:
        instrument_method(q4.Qwen4ExpLayerExtensionMixin,name,label)
    instrument_method(q4.Qwen4ExpAttentionDecoderLayer,'self_attention','FULL_attention_QSA')
    instrument_method(q35.Qwen3_5GatedDeltaNet,'forward','GDN')
    instrument_method(q4.Qwen4ExpPLELayer,'start_prefetch','PLE_gather')
    old=ModelRunner.forward;seen=set();cold_count=0
    @functools.wraps(old)
    def forward(runner,forward_batch,*args,**kwargs):
        nonlocal cold_count
        mode=str(forward_batch.forward_mode);bs=int(forward_batch.batch_size)
        force_eager=Path('/control/force-eager').is_file()
        sample=(Path('/control/op-profile.json').is_file() and bs>=1 and (mode,bs,force_eager) not in seen
                and (forward_batch.forward_mode.is_decode() or forward_batch.forward_mode.is_extend()))
        saved_prefill=runner.prefill_cuda_graph_runner
        force_prefill_eager=Path("/control/force-prefill-eager").is_file()
        if force_prefill_eager and forward_batch.forward_mode.is_extend():runner.prefill_cuda_graph_runner=None
        saved=runner.decode_cuda_graph_runner
        if force_eager:runner.decode_cuda_graph_runner=None
        state=None;out=None;started=time.monotonic_ns()
        cpu_profile=None
        if Path('/control/cold-profile').is_file() and forward_batch.forward_mode.is_extend() and forward_batch.input_ids.numel()==500*bs and cold_count<4:
            import cProfile
            cpu_profile=cProfile.Profile();cold_count+=1;cpu_profile.enable()
        if sample:
            seen.add((mode,bs,force_eager));state={'rows':[],'stack':[]};TLS.state=state
            future=getattr(owner,'_active_future',None)
            if future is not None:future.result()
            kv_ready_ns=time.monotonic_ns()
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            stream=torch.cuda.current_stream(owner.device);a.record(stream)
        try:
            out=old(runner,forward_batch,*args,**kwargs)
            marker=Path('/control/correctness.json')
            if marker.is_file() and forward_batch.forward_mode.is_extend():
                label=json.loads(marker.read_text())['label']
                logits=getattr(getattr(out,'logits_output',None),'next_token_logits',None)
                if logits is not None:
                    rank=torch.distributed.get_rank()
                    dest=Path('/tmp/correctness');dest.mkdir(exist_ok=True)
                    torch.save(dict(logits=logits.detach().float().cpu(),input_ids=forward_batch.input_ids.detach().cpu(),
                        positions=forward_batch.positions.detach().cpu(),mode=mode,bs=bs,force_eager=force_eager,
                        graph=bool(getattr(out,'can_run_graph',False))),dest/f'{label}-r{rank}-{started}.pt')
            return out
        finally:
            ended=time.monotonic_ns();runner.decode_cuda_graph_runner=saved
            prefill_replays=int(getattr(getattr(saved_prefill,"backend",None),"_kvopt_replay_count",0))
            runner.prefill_cuda_graph_runner=saved_prefill
            if cpu_profile is not None:
                cpu_profile.disable()
                folder=Path('/tmp/cold-profile');folder.mkdir(exist_ok=True)
                cpu_profile.dump_stats(str(folder/f'rank{torch.distributed.get_rank()}-sample{cold_count}.prof'))
                owner._event('cold_cpu_profile',sample=cold_count,batch_size=bs,input_elements=int(forward_batch.input_ids.numel()),host_s=(ended-started)/1e9,diagnostic_only=True)
            if sample:
                b.record(stream);TLS.state=None
                stream.synchronize()  # Explicit diagnostic probe only, never a timed replay.
                samples=[]
                for row in state['rows']:
                    duration=row['a'].elapsed_time(row['b'])*1000
                    children=sum(x['a'].elapsed_time(x['b'])*1000 for x in state['rows'] if x['parent']==row['id'])
                    samples.append({k:v for k,v in row.items() if k not in ('a','b')}|{'gpu_us':duration,'exclusive_gpu_us':max(0,duration-children)})
                owner._event('operator_sample',mode=mode,batch_size=bs,force_eager=force_eager,
                             can_run_graph=bool(getattr(out,'can_run_graph',False)),
                             total_gpu_us=a.elapsed_time(b)*1000,samples=samples,diagnostic_only=True,kv_wait_before_profile_s=(kv_ready_ns-started)/1e9)
            owner._event('model_host_forward',mode=mode,batch_size=bs,start_ns=started,end_ns=ended,
                         can_run_graph=bool(getattr(out,'can_run_graph',False)),force_eager=force_eager,
                         input_elements=int(forward_batch.input_ids.numel()),diagnostic=sample,force_prefill_eager=force_prefill_eager,prefill_graph_replay_count=prefill_replays)
    ModelRunner.forward=forward

class ObservedLinker(Qwen38Linker):
    def offload(self,transfers):
        # Diagnostic A/B: restore the exact same immutable historical objects.
        # Decline writes through the linker's existing refusal contract, so a
        # completed suffix cannot change the next probe's prefix hit length.
        if Path('/control/freeze-diagnostic-store').is_file():
            self._event('diagnostic_offload_declined')
            return False
        return super().offload(transfers)

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);install(self)
        from prefill_diagnostic import install as install_diagnostic
        install_diagnostic(self)
        self._event('model_observation_ready',gpu_events_during_timing=False)

# Benchmark-only empty-state restoration, after all model/codec work is drained.
def calibration_clear_arena(self):
    super(ObservedLinker,self).reset()
    arena=getattr(self,'hbm',None)
    if arena is not None and Path('/control/reset-encoded-on-flush').is_file():
        assert not self.leases.requests
        with arena.lock:
            assert not arena.reservations
            before=len(arena.entries);size=arena.buffer.numel()
            arena.entries.clear();arena.free_by_offset={0:size};arena.offsets=[0]
            arena.by_size=[(size,0)];arena.total_free=size;arena.evictions=0
            self._event('calibration_arena_clear',entries_before=before,entries_after=0,free_bytes=size,arena_bytes=size,diagnostic_only=True)
ObservedLinker.reset=calibration_clear_arena
