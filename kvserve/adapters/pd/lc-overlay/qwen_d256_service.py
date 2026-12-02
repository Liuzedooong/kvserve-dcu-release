"""Native FP8 D256 kernels for the existing Qwen MixHQ+LC wire format."""
import ctypes
import os
import weakref
from pathlib import Path

import torch


ROOM_BIT = 1 << 26
ROOT = Path("/capture/d256")
PTR = ctypes.c_void_p
INT = ctypes.c_int
CHUNK = 16384
MAX_CHUNKS = 4096


def enabled(room):
    mode = os.environ.get("QWEN_PD_D256_SERVICE")
    return mode == "on" or (mode == "ab" and bool(room & ROOM_BIT))


class EncodePart(ctypes.Structure):
    _fields_ = [(field, PTR) for field in ("raw", "slots", "sizes", "offsets")]


class DecodePart(ctypes.Structure):
    _fields_ = [("wire", PTR), ("used", ctypes.c_longlong), ("pointers", PTR),
                ("minimum", PTR), ("scale", PTR)]


def bind(library, name, args):
    entry = getattr(library, name)
    entry.argtypes = args
    entry.restype = INT
    return entry


def check(status, operation):
    if status:
        raise RuntimeError(f"Qwen D256 {operation} failed: HIP status {status}")


class NativeD256:
    def __init__(self, device, pack_abi, restore_abi):
        self.device = device
        if os.environ.get("QWEN_D256_PAGE_BASE", "1") != "1":
            raise ValueError("D256 service requires the page-base FP8 kernel")
        self.library_paths = tuple(ROOT / name for name in (
            "libqwen-fused-page-base.so", "libqwen-pair.so", "libqwen-restore.so",
        ))
        self.front_lib, self.pair_lib, self.restore_lib = (
            ctypes.CDLL(str(path)) for path in self.library_paths
        )
        print(f"QWEN_D256_FRONT_LIBRARY {self.library_paths[0].name}", flush=True)
        self.pack = bind(self.front_lib, "qwen_pack", pack_abi)
        self.pack_key_split = bind(self.front_lib,"qwen_pack_key_split",[PTR]*9+[INT]*3+[PTR])
        self.key_scratch = None
        fuses_key = getattr(self.front_lib, "qwen_front_fuses_key", None)
        if fuses_key is not None:
            fuses_key.argtypes = []
            fuses_key.restype = INT
        self.fuses_key = fuses_key is not None and fuses_key() == 1
        self.restore = bind(self.restore_lib, "qwen_lc_writeback", restore_abi)
        direct_abi = [ctypes.c_ulonglong, DecodePart, DecodePart, PTR, PTR, PTR, INT, PTR, PTR, PTR, PTR]
        self.restore_direct = bind(self.restore_lib, "qwen_lc_writeback_direct", direct_abi)
        self.restore_offsets = torch.empty((2, MAX_CHUNKS), dtype=torch.int32, device=device)
        self.host_error = torch.empty((), dtype=torch.int32, pin_memory=True)
        self.host_error_value = INT.from_address(self.host_error.data_ptr())
        self.stage = bind(self.pair_lib, "qwen_lc_stage", [EncodePart, INT, PTR])
        self.finish = bind(self.pair_lib, "qwen_lc_finish_pair",
                           [EncodePart, EncodePart, INT, INT, PTR, PTR, PTR])
        self.lengths = torch.empty(2, dtype=torch.int32, device=device)
        self.host_lengths = torch.empty(2, dtype=torch.int32, pin_memory=True)
        self.host = (INT * 2).from_address(self.host_lengths.data_ptr())
        self.sizes = {p: torch.empty(MAX_CHUNKS, dtype=torch.int16, device=device) for p in ("k", "v")}
        self.offsets = {p: torch.empty(MAX_CHUNKS, dtype=torch.int32, device=device) for p in ("k", "v")}
        self.slots = {}
        self.completion = None
        self._release_completion = None
        self._closed = False
        self._wait_completion = None
        if os.environ.get("QWEN_D256_MAPPED_COMPLETION", "1") == "1" and hasattr(
            self.pair_lib, "qwen_completion_wait"
        ):
            self._create_completion = bind(self.pair_lib, "qwen_completion_create", [PTR])
            self._wait_completion = bind(
                self.pair_lib, "qwen_completion_wait", [PTR, PTR, PTR, PTR, ctypes.c_uint]
            )
            self._destroy_completion = bind(self.pair_lib, "qwen_completion_destroy", [PTR])

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._release_completion is not None:
            check(self._release_completion(), "native completion release")
            self.completion = None


    def split_key(self, inputs, payload, symbols, layers, groups, stream):
        if self.fuses_key:
            return self.pack_key_split(*inputs, *payload, None, layers, groups, 256, stream)
        if self.key_scratch is None or self.key_scratch.numel() < symbols:
            self.key_scratch = torch.empty(symbols, dtype=torch.int16, device=self.device)
        return self.pack_key_split(*inputs,*payload,self.key_scratch.data_ptr(),layers,groups,256,stream)

    def restore_frame(self, chain, ends, indices, signs, lookup, groups, device_error, stream):
        check(self.restore_direct(chain, *ends, indices, signs, lookup, groups,
                                  self.restore_offsets.data_ptr(), device_error,
                                  self.host_error.data_ptr(), stream), "direct LC restore")
        if self.host_error_value.value:
            raise ValueError("Invalid fused LC frame")

    def stage_part(self, part, raw, symbols, stream):
        slots = self.slots.get(part)
        if slots is None or slots.numel() < symbols:
            slots = torch.empty(symbols, dtype=torch.uint8, device=self.device)
            self.slots[part] = slots
        job = EncodePart(raw.data_ptr(), slots.data_ptr(), self.sizes[part].data_ptr(),
                         self.offsets[part].data_ptr())
        check(self.stage(job, symbols // CHUNK, stream.cuda_stream), f"{part} LC stage")
        return job

    def finish_parts(self, key, value, symbols, suffix, frame, stream):
        if self._closed:
            raise RuntimeError("Qwen D256 codec is closed")
        if self._wait_completion is not None and self.completion is None:
            handle = PTR()
            check(self._create_completion(ctypes.byref(handle)), "native completion allocation")
            self.completion = handle
            self._release_completion = weakref.finalize(self, self._destroy_completion, handle)
            # HIP may already be shutting down when the process exits.
            self._release_completion.atexit = False
        max_frame = 2 * (symbols + suffix) + 7
        if frame.numel() < max_frame:
            raise ValueError("Qwen D256 pair frame capacity exceeded")
        check(self.finish(key, value, symbols // CHUNK, suffix, frame.data_ptr(),
                          self.lengths.data_ptr(), stream.cuda_stream), "pair frame assembly")
        if self.completion is None:
            self.host_lengths.copy_(self.lengths, non_blocking=True)
            stream.synchronize()
        else:
            check(self._wait_completion(self.completion, self.lengths.data_ptr(),
                                        self.host, stream.cuda_stream, 20000), "native completion wait")
        lengths = tuple(self.host)
        if any(not 0 < used <= symbols for used in lengths):
            raise ValueError("Invalid D256 pair frame lengths")
        return lengths
