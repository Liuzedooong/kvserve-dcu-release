"""Regression: a multi-chunk P/D pull must not overwrite the first wire batch."""
import ast
from pathlib import Path
from types import SimpleNamespace


def test_remote_destination_offsets_across_parallel_chunks():
    source = Path(__file__).resolve().parents[1] / "vllm028/pd.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "PagedTransfer")
    send = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                and n.name == "send")
    namespace = {}
    module = ast.fix_missing_locations(ast.Module(
        body=[ast.ClassDef(name="Sender", bases=[], keywords=[],
                           body=[send], decorator_list=[])], type_ignores=[]
    ))
    exec(compile(module, str(source), "exec"), namespace)
    sender = namespace["Sender"]()
    page_bytes = 1920
    encoded = SimpleNamespace(ptr=123000, stride=4096, page_bytes=page_bytes,
                              event=SimpleNamespace(synchronize=lambda: None))
    registered = []
    class Runtime:
        payload_bytes = page_bytes
        raw_bytes = 4096
        def encode(self, ids):
            registered.append(tuple(ids))
            return encoded
    sent = []
    sender.runtime = Runtime()
    sender.batch = 8
    sender.worker = SimpleNamespace(_send_blocks=lambda peer, src, dst, lengths:
                                    sent.append((peer, src, dst, lengths)) or 0)
    ids = list(range(21))
    transferred = sender.send("receiver", 500000, ids)
    assert transferred == 21 * page_bytes
    assert registered == [tuple(range(8)), tuple(range(8, 16)), tuple(range(16, 21))]
    assert len(sent) == 3
    assert [s[2][0] for s in sent] == [500000, 500000+8*page_bytes, 500000+16*page_bytes]
    assert [s[2][-1] for s in sent] == [500000+7*page_bytes,
                                        500000+15*page_bytes, 500000+20*page_bytes]
    all_targets = [ptr for _, _, destinations, _ in sent for ptr in destinations]
    assert all_targets == [500000+i*page_bytes for i in range(21)]
