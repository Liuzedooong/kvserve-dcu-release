import json,subprocess,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from runtime import ROLE,checked,read
work=Path(sys.argv[1]);name=sys.argv[2]
p=subprocess.run(['docker','inspect',name],capture_output=True,text=True)
if p.returncode:raise SystemExit(0)
x=json.loads(p.stdout)[0];assert x['Config']['Labels']['scnet.role']==ROLE
d=work/('evidence-'+name);d.mkdir(exist_ok=True)
(d/'container.json').write_text(p.stdout)
with (d/'model.log').open('w') as f:subprocess.run(['docker','logs',name],stdout=f,stderr=subprocess.STDOUT)
for rank in range(read(work/'PLAN.json').get('pd_tp',2)):
 subprocess.run(['docker','cp',name+f':/tmp/kvopt-graph-capture-rank{rank}.jsonl',str(d/f'graph-capture-rank{rank}.jsonl')],capture_output=True)
checked(['docker','stop','-t','25',name])
