"""Measure cache readiness at attention return, using the actual Prefill stream."""
import json
import logging
import os
import threading
import time

import torch

_ENABLED = os.environ.get("QWEN_KV_LAYER_PROBE") == "1"
from qwen_kv_tune import TUNE_QSA_TAIL, active

logger = logging.getLogger(__name__)
_current = threading.local()
_PENDING = {}


def run_prefill(batch, run):
    if not _ENABLED:
        return run(batch)
    sample = {"rooms": [req.bootstrap_room for req in batch.reqs],
              "weights": [len(req.origin_input_ids) for req in batch.reqs],
              "layers": [], "marks": [], "start": None, "end": None, "submit_ns": time.monotonic_ns(),
              "tune_qsa_tail": bool(batch.reqs) and all(
                  req.bootstrap_room is not None and len(req.origin_input_ids)==4096
                  and active(req.bootstrap_room,TUNE_QSA_TAIL) for req in batch.reqs)}
    _current.sample = sample
    try:
        result = run(batch)
    finally:
        _current.sample = None
    if sample["start"] is not None and sample["end"] is not None:
        _PENDING[id(result)] = sample
    return result


def qsa_tail_active():
    active_batch=getattr(_current,"sample",None)
    return active_batch is not None and active_batch["tune_qsa_tail"]


def _event():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def start_model(forward_batch):
    sample = getattr(_current, "sample", None)
    if (sample is not None and sample["start"] is None
            and forward_batch.forward_mode.is_extend() and not forward_batch.forward_mode.is_idle()):
        sample["start"] = _event()
        sample["model_entry_ns"] = time.monotonic_ns()


def mark(name, layer=None):
    if layer is not None and layer > 3:
        return
    sample = getattr(_current, "sample", None)
    if sample is not None and sample["start"] is not None and sample["end"] is None:
        host_ns = time.monotonic_ns()
        sample["marks"].append((name, layer, host_ns, _event()))


def mark_attention(layer):
    sample = getattr(_current, "sample", None)
    if sample is not None and sample["start"] is not None and sample["end"] is None:
        sample["layers"].append((layer, _event()))


def end_model():
    sample = getattr(_current, "sample", None)
    if sample is not None and sample["start"] is not None and sample["end"] is None:
        sample["end"] = _event()


def report(result):
    sample = _PENDING.pop(id(result), None)
    if sample is None:
        return
    start, end = sample.pop("start"), sample.pop("end")
    layers = sample.pop("layers")
    marks = sample.pop("marks")
    if not end.query() or not all(event.query() for _, event in layers):
        logger.info("QWEN_KV_LAYER_READY_INCOMPLETE rooms=%s", sample["rooms"])
        return
    sample["observed_ns"] = time.monotonic_ns()
    sample["model_ms"] = start.elapsed_time(end)
    sample["layers"] = [[idx, round(event.elapsed_time(end), 6)] for idx, event in layers]
    sample["marks"] = [
        [name, layer, host_ns, round(start.elapsed_time(event), 6)]
        for name, layer, host_ns, event in marks if event.query()
    ]
    logger.info("QWEN_KV_LAYER_READY %s", json.dumps(sample, separators=(",", ":")))


def mark_qsa_batch(rooms, count, elapsed):
    logger.info("QWEN_KV_QSA_BATCH rooms=%s entries=%d elapsed_ms=%.3f",
                ",".join(map(str,rooms)), count, elapsed*1e3)
