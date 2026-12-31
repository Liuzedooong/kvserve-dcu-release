"""Thin lazy sys.meta_path hook for Step5 vLLM 0.28.1 (HcuGPUModelRunnerV2).

Zero torch/vllm imports at startup. Loads one fixed implementation per worker.
Wraps vllm_hcu.v1.step5_execution.execute_model for prefix tracking, in-place compress,
and continuation_kl (pp_rank=1, all tp_ranks participate in compute_logits).
"""

from __future__ import annotations

import importlib
import importlib.abc
import json
import os
import sys
import threading
import traceback
from pathlib import Path

CTRL_FILE = os.environ.get("KVS_CTRL_FILE", "")
_TARGETS = {"vllm_hcu.v1.step5_execution"}
_PATCHED: set[str] = set()
_TL = threading.local()
_IMPL_MOD = None


def _get_impl():
    global _IMPL_MOD
    if _IMPL_MOD is None:
        _IMPL_MOD = importlib.import_module("hook_impl")
    return _IMPL_MOD


def _read_ctrl():
    if not CTRL_FILE or not os.path.exists(CTRL_FILE):
        return None
    try:
        return json.loads(Path(CTRL_FILE).read_text())
    except Exception:
        return None


def _patch_module(fullname: str, mod) -> None:
    if fullname in _PATCHED:
        return
    _PATCHED.add(fullname)

    if fullname == "vllm_hcu.v1.step5_execution":
        orig_exec = getattr(mod, "execute_model", None)
        if orig_exec is None or getattr(orig_exec, "_kvs_wrapped", False):
            return

        def wrapped_execute_model(self, scheduler_output, *args, **kwargs):
            dummy_run = bool(kwargs.get("dummy_run", False))
            ctrl = None if dummy_run else _read_ctrl()
            if (
                ctrl
                and ctrl.get("mode") in ("prefill", "compress")
                and not getattr(self, "_kvs_pa_wrapped", False)
            ):
                orig_pa = self.prepare_attn

                def _wrapped_pa(input_batch, *pa_a, **pa_kw):
                    out_pa = orig_pa(input_batch, *pa_a, **pa_kw)
                    try:
                        self._kvs_last_bt = out_pa[0]
                        self._kvs_last_ib = input_batch
                    except Exception:
                        pass
                    return out_pa

                self.prepare_attn = _wrapped_pa
                self._kvs_pa_wrapped = True

            out = orig_exec(self, scheduler_output, *args, **kwargs)

            if ctrl and ctrl.get("mode") in (
                "prefill",
                "compress",
                "continuation_kl",
                "hit",
            ):
                try:
                    _get_impl().handle_after_execute(self, scheduler_output, ctrl)
                except Exception:
                    tb = traceback.format_exc()
                    print(tb, flush=True)
                    try:
                        od = Path(ctrl["out_dir"])
                        od.mkdir(parents=True, exist_ok=True)
                        pp = int(getattr(self, "pp_rank", -1))
                        tp = int(getattr(self, "tp_rank", -1))
                        (
                            od
                            / f"err_{ctrl.get('tag', 'x')}_pp{pp}_r{tp}_{os.getpid()}.txt"
                        ).write_text(tb)
                    except Exception:
                        pass
            return out

        wrapped_execute_model._kvs_wrapped = True
        mod.execute_model = wrapped_execute_model
        print(
            "[kvs_s5_hook] lazily patched vllm_hcu.v1.step5_execution.execute_model",
            flush=True,
        )


class _WrappingLoader:
    def __init__(self, fullname: str, orig_loader):
        self._fullname = fullname
        self._orig = orig_loader

    def __getattr__(self, name: str):
        return getattr(self._orig, name)

    def exec_module(self, module):
        self._orig.exec_module(module)
        _patch_module(self._fullname, module)


class _KVSHookFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS or fullname in _PATCHED:
            return None
        if getattr(_TL, "busy", False):
            return None
        _TL.busy = True
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _WrappingLoader(fullname, spec.loader)
                    return spec
            return None
        finally:
            _TL.busy = False


if CTRL_FILE:
    sys.meta_path.insert(0, _KVSHookFinder())
    for _mname in list(_TARGETS):
        if _mname in sys.modules:
            _patch_module(_mname, sys.modules[_mname])
