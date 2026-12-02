import json,hashlib
from pathlib import Path
from qwen_mixhq_profile import kv_head_for_rank
def rank_levels(rank,tp=4):
 head=kv_head_for_rank(rank,tp)
 p=Path(__file__).with_name('handoff115-head-mask.json');raw=p.read_bytes();m=json.loads(raw)
 return [3 if m[str(l)]==head else 2 for l in range(3,48,4)],hashlib.sha256(raw).hexdigest(),head
