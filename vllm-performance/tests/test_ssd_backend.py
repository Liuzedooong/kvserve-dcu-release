"""Check that file-backed KV really travels through aligned O_DIRECT I/O."""
import os
from pathlib import Path

import pytest

from local_ssd.ssd_backend import DirectSSDBackend, align


class NoOpStore:
    def close(self):
        pass


def test_ssd_alignment_and_real_direct_io():
    if not hasattr(os, 'O_DIRECT'):
        pytest.skip('requires Linux O_DIRECT')
    root = Path(os.environ['TEST_LOCAL_SSD_ROOT'])
    assert str(root).startswith('/localssd/')
    target = root / 'roundtrip'
    target.mkdir(exist_ok=False)
    backend = DirectSSDBackend(NoOpStore(), str(target), max_bytes=align(6100)*2)
    assert align(1)==4096 and align(6100)==8192
    try:
        src = bytes((i*7+113) & 255 for i in range(6100))
        assert backend._slot_for_write('one', len(src)) == (0, True)
        backend._physical_write(0, src)
        backend.index['one'] = (0, len(src))
        assert backend._physical_read(0, len(src)) == src
        assert backend.stats['physical_write_bytes'] == 8192
        assert backend.stats['physical_read_bytes'] == 8192
        assert backend.stats['read_calls'] == backend.stats['write_calls'] == 1
        assert backend._slot_for_write('two', len(src)) == (1, True)
        backend.index['two']=(1,len(src))
        assert backend._slot_for_write('three', len(src)) == (0,True)
        assert list(backend.index) == ['two']
        assert backend.stats['evictions'] == 1
    finally:
        backend.close()
