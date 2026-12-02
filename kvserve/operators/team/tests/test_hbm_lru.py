"""HBM residency always evicts the oldest unleased page, never refuses to admit."""
from collections import OrderedDict
import ast
from pathlib import Path

import pytest


def get_reserve():
    source=Path(__file__).resolve().parents[1]/'store_base/hbm_capacity/unified_store.py'
    tree=ast.parse(source.read_text())
    cls=next(x for x in tree.body if isinstance(x,ast.ClassDef)
             and x.name=='UnifiedHBMStore')
    method=next(x for x in cls.body if isinstance(x,ast.FunctionDef)
                and x.name=='_reserve')
    code=ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace={}
    exec(compile(code,str(source),'exec'),namespace)
    return namespace['_reserve']


class FakeLeases:
    def __init__(self,keys=()):
        self.keys=set(keys)
    def pinned(self,key):
        return key in self.keys


class FakeHBM:
    def __init__(self):
        self.free=[]
        self.entries=OrderedDict((k,i) for i,k in enumerate(('old','middle','new')))
        self.pinned=set()
        self.request_leases=FakeLeases()
        self.stats={'evicted':0}
        self.events=[]
        self.trace_evictions = True

    def _event(self, kind, **fields):
        self.events.append((kind, fields))


def test_lru_evicts_oldest_unleased_and_never_rejects():
    reserve=get_reserve()
    cache=FakeHBM()
    assert reserve(cache)==0
    assert list(cache.entries)==['middle','new']
    assert cache.stats['evicted']==1
    cache.pinned={'middle'}
    cache.request_leases=FakeLeases({'new'})
    with pytest.raises(RuntimeError,match='all slots are leased'):
        reserve(cache)
    assert list(cache.entries)==['middle','new']
    cache.request_leases=FakeLeases()
    assert reserve(cache)==2
    assert list(cache.entries)==['middle']
    assert cache.stats['evicted']==2


def test_slot_recycling_precedes_lru_eviction():
    reserve=get_reserve()
    cache=FakeHBM()
    cache.free=[9]
    assert reserve(cache)==9
    assert len(cache.entries)==3
    assert cache.stats['evicted']==0


def test_lru_eviction_count_without_per_victim_logging():
    reserve = get_reserve()
    cache = FakeHBM()
    cache.trace_evictions = False
    assert reserve(cache) == 0
    assert cache.stats['evicted'] == 1
    assert cache.events == []
