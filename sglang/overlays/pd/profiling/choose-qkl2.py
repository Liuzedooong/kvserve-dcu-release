from pathlib import Path
from statistics import median
import json

rows=[json.loads(line) for line in Path("profiling/qkl2-micro.jsonl").read_text().splitlines()]
assert {r["rows"] for r in rows}=={8192,16384,20480,24576,32768}
by_shape={}
across={}
for r in rows:
    stock=r["options"][0]
    values=[v for v in r["options"][1:] if v.get("median_ms") and v["accepted"]]
    assert values,r["rows"]
    best=min(values,key=lambda v:v["median_ms"])
    assert best["median_ms"]<stock["median_ms"],(r["rows"],best,stock)
    by_shape[str(r["rows"])]=best["plan"]
    for v in values:
        across.setdefault(tuple(v["plan"]),[]).append(v["median_ms"]/stock["median_ms"])
    print(r["rows"], round(stock["median_ms"],4),round(best["median_ms"],4),best["plan"],flush=True)
eligible={k:v for k,v in across.items() if len(v)==len(rows)}
assert eligible
by_shape["default"]=min(eligible,key=lambda k:median(eligible[k]))
Path("profiling/qkl2-plan.json").write_text(json.dumps(by_shape,indent=2)+"\n")
