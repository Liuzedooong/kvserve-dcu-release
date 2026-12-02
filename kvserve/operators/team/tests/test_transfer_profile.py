"""Guard disabled/native and explicit fixed-profile selection independently of GPU."""
import ast
from pathlib import Path
import pytest


def load_selector():
    source = Path(__file__).resolve().parents[1] / "vllm028" / "pd.py"
    module = ast.parse(source.read_text())
    nodes = [node for node in module.body if isinstance(node, ast.FunctionDef)
             and node.name == "select_transfer_profile"]
    assert len(nodes) == 1
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["select_transfer_profile"]


def test_native_and_fixed_compression_selection():
    choose = load_selector()
    assert choose({}) is None
    assert choose({"kvserve_profile": "raw"}) is None
    assert choose({"kvserve_profile": "disabled"}) is None
    assert choose({"kvserve_int4": False}) is None
    assert choose({"kvserve_int4": True}) == "int4-g128"
    assert choose({"kvserve_profile": "int4-g128"}) == "int4-g128"
    assert choose({"kvserve_profile": "int8-g128"}) == "int8-g128"
    with pytest.raises(ValueError, match="Conflicting"):
        choose({"kvserve_int4": True, "kvserve_profile": "int8-g128"})
    with pytest.raises(TypeError, match="string"):
        choose({"kvserve_profile": 5})
    with pytest.raises(TypeError, match="boolean"):
        choose({"kvserve_int4": 1})
