import json
from statistics import median
import torch
from gdn_qkl2 import fused,reference


def compare(m):
    x=torch.randn((m,5120),dtype=torch.bfloat16,device="cuda")
    x[:2].zero_()
    x[2:4].mul_(.001)
    want=reference(x)
    opts={None:lambda:reference(x)}
    for b,r,w in ((1024,8,4),(2048,8,4),(2048,16,4),(2048,16,8),(4096,16,8),(4096,32,8),
                  (2048,32,4),(1024,16,2),(1024,8,2),(4096,16,4)):
        for mul in (False,True):
            setting=(b,r,w,mul)
            opts[setting]=lambda arg=setting:fused(x,*arg)
    records={}
    valid=[]
    for setting,run in opts.items():
        try:
            y=run()
            exact=[bool(torch.equal(a,b)) for a,b in zip(y,want,strict=True)]
            records[setting]=dict(exact=exact,times=[])
            if all(exact):
                valid.append(setting)
            else:
                records[setting]["relative_rms"]=[
                    float((a.float()-b.float()).square().mean().sqrt()/b.float().square().mean().sqrt())
                    for a,b in zip(y,want,strict=True)]
        except Exception as exc:
            records[setting]=dict(error=repr(exc)[:450])
    for i in range(5):
        for setting in (valid if i%2==0 else reversed(valid)):
            a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(5):
                opts[setting]()
            b.record()
            b.synchronize()
            records[setting]["times"].append(a.elapsed_time(b)/5)
    for setting in valid:
        records[setting]["median_ms"]=median(records[setting]["times"])
    print(json.dumps(dict(rows=m,options=[dict(plan=k,**v) for k,v in records.items()])),flush=True)


if __name__=="__main__":
    torch.manual_seed(3782)
    for m in (8192,16384,20480,24576,32768):
        compare(m)
