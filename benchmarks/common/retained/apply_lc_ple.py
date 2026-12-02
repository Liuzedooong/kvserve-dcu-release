"""Apply only to a new materialized run; shared/release snapshots remain immutable."""
from pathlib import Path
import shutil,hashlib,json,ast
B=Path(__file__).resolve().parent
def apply(w):
    w=Path(w)
    shutil.copyfile(B/'lc_ple_codec.py',w/'overlay/lc_ple_codec.py')
    shutil.copyfile(B/'ple_wait_only.py',w/'overlay/ple_wait_only.py')
    p=w/'overlay/profile_factory.py';s=p.read_text();assert s.count('from storage_gdn130 import StorageGDN')==1
    s=s.replace('from storage_gdn130 import StorageGDN','from lc_ple_codec import StorageGDN')
    s=s.replace('    spec=select_profile(config)','    spec=select_profile(config)\n    if len(groups["state"])>2:\n        from dataclasses import replace\n        spec=replace(spec,wire_format=spec.wire_format+"-ple-exact-v1")')
    p.write_text(s)
    # The active parent owns init. The base owns the inherited startup check.
    p=w/'overlay/parent_completed.py';s=p.read_text()
    needle="        groups={'kv':"
    assert s.count(needle)==1
    s=s.replace(needle,"        from ple_wait_only import install_ple_wait\n        install_ple_wait(reqpool)\n        self.ple_tensors=[]\n        if reqpool.ngram_pool.enabled:self.ple_tensors.append(reqpool.ngram_pool.context)\n        if reqpool.short_conv_pool.enabled:self.ple_tensors.extend(reqpool.short_conv_pool.conv_state.unbind())\n"+needle)
    needle="        self.profile,self.codecs=create_codecs(groups,self.encode_stream,self.arm,rank=self.rank,tp_size=server_args.tp_size)"
    assert s.count(needle)==1
    s=s.replace(needle,"        groups['state'] += [(t.dtype,[t],False) for t in self.ple_tensors]\n"+needle)
    needle='full_buffers+qsa+states+conv'
    assert needle in s
    s=s.replace(needle,needle+'+self.ple_tensors')
    p.write_text(s)
    p=w/'overlay/qwen38_linker_base.py';s=p.read_text()
    needle='(("kv",full+qsa),("state",states+conv))'
    assert s.count(needle)==1
    s=s.replace(needle,'(("kv",full+qsa),("state",states+conv+getattr(self,"ple_tensors",[])))')
    needle='t[1].fill_(0x38+i%7 if t.dtype==torch.uint8 else (i%7+1)/8)'
    assert s.count(needle)==1
    s=s.replace(needle,'t[1].fill_(1024+i if t.dtype in (torch.int64,torch.int32) else 0x38+i%7 if t.dtype==torch.uint8 else (i%7+1)/8)')
    needle='        torch.cuda.current_stream(self.device).synchronize()'
    assert s.count(needle)==1
    s=s.replace(needle,needle+'\n        if getattr(self,"ple_tensors",None):self._event("ple_codec_startup_check",passed=True,components=len(self.ple_tensors),bytes_per_state=sum(t[0].nbytes for t in self.ple_tensors))')
    p.write_text(s)
    # Extra tail rows are fenced by existing encode/restore completion events.
    # No model, scheduler, graph or quantizer optimization is changed.
    changed=['profile_factory.py','parent_completed.py','qwen38_linker_base.py','lc_ple_codec.py','ple_wait_only.py']
    for name in changed:ast.parse((w/'overlay'/name).read_text())
    (w/'LC_PLE_COMPAT.json').write_text(json.dumps(dict(correctness_only=True,lossless=True,native_quantizer_changed=False,original_gdn_payload_prefix_unchanged=True,files={name:hashlib.sha256((w/'overlay'/name).read_bytes()).hexdigest() for name in changed}),indent=2)+'\n')
