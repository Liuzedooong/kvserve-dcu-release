"""HIP bindings for Qwen D256 fused MixHQ pack and write-back."""
import ctypes
import hashlib
import os
from pathlib import Path

import torch


class FusedMixHQ:
    def __init__(self, frames):
        self.current = os.environ.get("QWEN_PD_CURRENT_PATH") == "1"
        libpath = Path("/capture/libqwen-fused.so" if self.current else "/capture/libqwen-fused-base.so")
        self.lib = ctypes.CDLL(str(libpath))
        libraries = [libpath]
        if self.current:
            libraries += [Path("/capture/libqwen-encode-current.so"), Path("/capture/libqwen-restore-current.so")]
        self.digest = hashlib.sha256(b"".join(path.read_bytes() for path in libraries)).hexdigest()
        args = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        self.lib.qwen_pack.argtypes = args
        self.lib.qwen_restore.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        self.lib.qwen_pack.restype = self.lib.qwen_restore.restype = ctypes.c_int
        self.frames = frames
        device = frames.runtime.device
        self.ptrs = {
            part: torch.tensor([view.data_ptr() for view in views], dtype=torch.int64, device=device)
            for part, views in frames.views.items()
        }
        self.levels = {part: levels.to(torch.int32).contiguous() for part, levels in frames.levels.items()}
        self.fp8_bf16 = (torch.arange(256, device=device, dtype=torch.int16).to(torch.uint8)
                        .view(torch.float8_e5m2).to(torch.bfloat16))
        limit = torch.finfo(torch.float8_e5m2).max
        self.bf16_fp8 = (torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
                        .view(torch.bfloat16).clamp(-limit, limit).to(torch.float8_e5m2).view(torch.uint8))
        torch.cuda.current_stream(device).synchronize()

    def run(self, part, indices, shape, restore=False, candidate=False):
        groups, _, symbols, aux, _ = shape
        if not groups:
            return
        f = self.frames
        raw = f.arena[part]
        ptrs = (self.ptrs[part].data_ptr(), indices.data_ptr(), f.signs.data_ptr())
        stats = raw.data_ptr() + symbols
        payload = (raw.data_ptr(), stats, stats + aux // 2)
        common = (f.count, groups, int(part == "k"), int(f.order[part] == "channel"),
                  torch.cuda.current_stream(f.runtime.device).cuda_stream)
        if restore:
            status = self.lib.qwen_restore(*ptrs, self.bf16_fp8.data_ptr(), *payload, *common)
        else:
            inputs=(*ptrs,self.levels[part].data_ptr(),self.fp8_bf16.data_ptr())
            if candidate and part == "k" and f.order[part] == "token":
                status = self.d256.split_key(inputs,payload,symbols,f.count,groups,common[-1])
            else:
                pack = self.d256.pack if candidate else self.lib.qwen_pack
                status = pack(*inputs, *payload, *common)
        if status:
            raise RuntimeError(f"Qwen fused {'restore' if restore else 'pack'} failed: {status}")

    def enable_lc_writeback(self):
        suffix = "restore-current" if self.current else "writeback-base"
        self.lc = ctypes.CDLL(f"/capture/libqwen-{suffix}.so")
        entry = self.lc.qwen_lc_writeback
        entry.argtypes = [
            ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_longlong,
            *([ctypes.c_void_p] * 6), *([ctypes.c_int] * 3),
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        if self.current:
            entry.argtypes = entry.argtypes + [ctypes.c_void_p]
            self.lc_offsets = torch.empty(4096, dtype=torch.int32, device=self.frames.runtime.device)
        entry.restype = ctypes.c_int
        self.lc_error = torch.zeros((), dtype=torch.int32, device=self.frames.runtime.device)

    def restore_lc(self, part, indices, shape, wire, used, candidate=False):
        groups, _, symbols, aux, _ = shape
        f = self.frames
        stats = f.arena[part].data_ptr() + symbols
        offsets = (self.lc_offsets.data_ptr(),) if self.current else ()
        entry = self.d256.restore if candidate else self.lc.qwen_lc_writeback
        status = entry(
            f.runtime.chain, wire.data_ptr(), used, self.ptrs[part].data_ptr(),
            indices.data_ptr(), f.signs.data_ptr(), self.bf16_fp8.data_ptr(),
            stats, stats + aux // 2, groups, int(part == "k"), int(f.order[part] == "channel"),
            *offsets, self.lc_error.data_ptr(), torch.cuda.current_stream(f.runtime.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Qwen LC write-back launch failed: {status}")

    def restore_lc_frame(self, indices, shape, frame, k_size, v_offset, v_size):
        from qwen_d256_service import DecodePart

        f = self.frames
        groups, _, _, aux, _ = shape
        wire = frame.data_ptr()
        parts = (
            DecodePart(wire, k_size, self.ptrs["k"].data_ptr(), wire + k_size,
                       wire + k_size + aux // 2),
            DecodePart(wire + v_offset, v_size, self.ptrs["v"].data_ptr(), wire + v_offset + v_size,
                       wire + v_offset + v_size + aux // 2),
        )
        self.d256.restore_frame(
            f.runtime.chain, parts, indices.data_ptr(), f.signs.data_ptr(), self.bf16_fp8.data_ptr(),
            groups, self.lc_error.data_ptr(), f.runtime.stream.cuda_stream,
        )

    def enable_d256(self):
        from qwen_d256_service import NativeD256

        self.d256 = NativeD256(self.frames.runtime.device, self.lib.qwen_pack.argtypes,
                               self.lc.qwen_lc_writeback.argtypes)
        paths = self.d256.library_paths
        self.digest = hashlib.sha256(bytes.fromhex(self.digest) +
                                     b"".join(path.read_bytes() for path in paths)).hexdigest()

    def enable_lc_encode(self):
        self.encoder = ctypes.CDLL("/capture/libqwen-encode-current.so")
        entry = self.encoder.qwen_lc_encode
        entry.argtypes = [ctypes.c_void_p, ctypes.c_int] + [ctypes.c_void_p] * 6
        entry.restype = ctypes.c_int
        device = self.frames.runtime.device
        self.enc_offsets = torch.empty(4096, dtype=torch.int32, device=device)
        self.enc_sizes = torch.empty(4096, dtype=torch.int16, device=device)
        self.enc_used = torch.empty((), dtype=torch.int32, device=device)
        self.enc_slots = None

    def encode_lc(self, raw, symbols, wire):
        if symbols % 16384:
            raise ValueError("Expected complete 16 KiB LC chunks")
        device = self.frames.runtime.device
        if self.enc_slots is None or self.enc_slots.numel() < symbols:
            self.enc_slots = torch.empty(symbols, dtype=torch.uint8, device=device)
        stream = torch.cuda.current_stream(device).cuda_stream
        status = self.encoder.qwen_lc_encode(
            raw.data_ptr(), symbols // 16384, wire.data_ptr(), self.enc_slots.data_ptr(),
            self.enc_sizes.data_ptr(), self.enc_offsets.data_ptr(), self.enc_used.data_ptr(), stream,
        )
        if status:
            raise RuntimeError(f"Qwen LC encode launch failed: {status}")
        return self.enc_used.item()
