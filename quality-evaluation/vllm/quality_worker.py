"""vLLM RPC extension for capture and one-time prefill cache replay."""

from pathlib import Path
from types import MethodType

import torch

from cache_snapshot import capture, live_requests, rank_id, restore, save_atomic
from quality_inputs import token_fingerprint


def wave_path(folder, stage, sid, rank):
    return Path(folder) / stage / sid / f"rank{rank}.pt"


class QualityWorker:
    def quality_install(self):
        runner = self.model_runner
        if type(runner).__name__ != "HcuGPUModelRunnerV2":
            raise ValueError(f"Unexpected vLLM cache runner: {type(runner).__name__}")
        runner._quality_wave = None
        original_execute = runner.execute_model

        def execute(this, scheduler, *args, **kwargs):
            state = this._quality_wave
            if state is None:
                return original_execute(scheduler, *args, **kwargs)
            return execute_wave(this, scheduler, state, original_execute, args, kwargs)

        runner.execute_model = MethodType(execute, runner)
        if hasattr(runner, "_model_forward"):
            original_forward = runner._model_forward

            def forward(this, *args, **kwargs):
                before_forward(this)
                return original_forward(*args, **kwargs)

            runner._model_forward = MethodType(forward, runner)
        else:
            runner.model.register_forward_pre_hook(lambda module, args: before_forward(runner))
        return rank_id()

    def quality_configure(self, wave):
        self.model_runner._quality_wave = None if wave is None else {
            **wave, "requests": {}, "prefill": {}, "receipts": {}, "scheduled": set(), "peak": 0,
        }

    def quality_results(self):
        wave = self.model_runner._quality_wave
        return {"rank": rank_id(), "prefill": wave["prefill"], "receipts": wave["receipts"], "peak": wave["peak"]}


def execute_wave(runner, scheduler, state, execute, args, kwargs):
    if scheduler.scheduled_cached_reqs.resumed_req_ids:
        raise ValueError("Request preemption invalidates this paired capture/replay batch")
    requests = state["requests"]
    for request in scheduler.scheduled_new_reqs:
        sid = request.sampling_params.extra_args["quality_sample_id"]
        expected = state["samples"][sid]
        if (request.num_computed_tokens != 0 or len(request.prompt_token_ids) != expected["tokens"]
                or token_fingerprint(request.prompt_token_ids) != expected["fingerprint"]):
            raise ValueError(f"Cached or different prompt for {sid}")
        if sid in state["prefill"]:
            raise ValueError(f"Repeated vLLM request for {sid}")
        requests[request.req_id] = sid
        state["prefill"][sid] = []
    state["scheduled"] = set(scheduler.num_scheduled_tokens)
    state["peak"] = max(state["peak"], len(state["scheduled"]))
    prefill = {}
    for rid, scheduled in scheduler.num_scheduled_tokens.items():
        sid = requests[rid]
        length = state["samples"][sid]["tokens"]
        done = sum(step["tokens"] for step in state["prefill"][sid])
        if done < length:
            prefill[rid] = (sid, min(scheduled, length - done), length, done)
    if prefill:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
    result = execute(scheduler, *args, **kwargs)
    if prefill:
        end.record()
        end.synchronize()
        elapsed = start.elapsed_time(end)
        if elapsed <= 0:
            raise ValueError("Missing vLLM prefill GPU timing")
        for rid, (sid, count, length, done) in prefill.items():
            state["prefill"][sid].append({"tokens": count, "gpu_ms": elapsed, "request_id": rid})
            if state["arm"] == "capture" and done + count == length:
                req = live_requests(runner)[rid]
                if req.num_prompt_tokens != length or req.num_computed_tokens != done:
                    raise ValueError(f"Invalid vLLM prefill capture boundary for {sid}")
                payload = capture(runner, req, length)
                save_atomic(payload, wave_path(state["folder"], "captured", sid, payload["rank"]))
    for rid in scheduler.finished_req_ids:
        requests.pop(rid, None)
    return result


def before_forward(runner):
    state = runner._quality_wave
    if state is None or state["arm"] != "compressed":
        return
    rank = rank_id()
    for rid, req in live_requests(runner).items():
        if rid not in state["scheduled"] or req.num_computed_tokens != req.num_prompt_tokens:
            continue
        sid = state["requests"][rid]
        if sid in state["receipts"]:
            raise ValueError(f"Repeated replay for {sid}/rank{rank}")
        packed = torch.load(wave_path(state["folder"], "restored", sid, rank),
                            map_location="cpu", weights_only=False)
        info = packed["receipt"]
        if (info["sample_id"] != sid or info["rank"] != rank
                or info["prompt_tokens"] != req.num_prompt_tokens):
            raise ValueError(f"Wrong replay state for {sid}/rank{rank}")
        restore(runner, req, packed["entries"])
        state["receipts"][sid] = {**info, "before_first_decode": True}
