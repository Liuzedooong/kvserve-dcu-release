from pathlib import Path
import shutil,json,hashlib,ast
B=Path(__file__).resolve().parent
def apply(w):
 w=Path(w);p=w/'overlay/parent_completed.py';s=p.read_text()
 needle='        install_ple_wait(reqpool)\n'
 assert s.count(needle)==1
 s=s.replace(needle,needle+"        if self.arm=='composed':\n            from lc_ingress import install as install_lc_ingress\n            install_lc_ingress(self)\n")
 p.write_text(s);shutil.copyfile(B/'lc_ingress100.py',w/'overlay/lc_ingress.py')
 # Secondary requests use a fresh cache namespace and rebuild their history.
 # Only the physical-I/O snapshot aliases the live primary server container.
 cross=w/'cross_runtime.py'
 cross.write_text('import sys,os\nsys.path.insert(0,os.environ["KVSERVE_RELEASE_COMMON"])\nfrom runtime import snapshot\ndef disk_snapshot(tag):return snapshot(os.environ.get("KVSERVE_IO_REFERENCE_TAG",tag))\n')
 for f in (p,w/'overlay/lc_ingress.py'):ast.parse(f.read_text())
 m=w/'LC_PLE_COMPAT.json';d=json.loads(m.read_text());d['before_ingress_parent_sha256']=d['files']['parent_completed.py']
 d['files']['parent_completed.py']=hashlib.sha256(p.read_bytes()).hexdigest();m.write_text(json.dumps(d,indent=2)+'\n')
 d=dict(LC_only=True,RAW_changed=False,model_arithmetic_changed=False,codecs_changed=False,
  graph_changed=False,window_ms=100,early_flush_at_native_running_cap=True,window_inside_client_TTFT=True,
  native_broadcast_count_unchanged=True,active_decode_not_delayed=True,
  stability_io_measurement_alias_only=True,primary_and_secondary_input_body_unchanged=True,
  files={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (p,w/'overlay/lc_ingress.py',cross)})
 (w/'LC_BURST_COMPAT.json').write_text(json.dumps(d,indent=2)+'\n')
