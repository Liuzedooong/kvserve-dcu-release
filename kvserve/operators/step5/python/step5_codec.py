"""Step5 DCU codec. Public calls are synchronous. No serving-framework imports."""
from __future__ import annotations

import ctypes as ct
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from profile313 import mask as select_mask

ROOT = Path(__file__).resolve().parents[1]
MAIN4, MAIN128, SIDE, T11 = 0x31435A4D, 0x38435A4D, 0x39584153, 0x31314254
HEADS = json.loads((ROOT / "python/mask.json").read_text(encoding="utf-8"))["high"]


def _require(ok, what):
    if not ok:
        raise ValueError(what)


@dataclass(frozen=True)
class Parts:
    """Main pages in layer order, DSA in DSA-layer order and T11 source bytes."""
    layers: tuple
    index: torch.Tensor
    tail: Optional[torch.Tensor]


@dataclass(frozen=True)
class Packet:
    """Exact wire slices. Each entry owns or references its device storage."""
    layout: str
    main: tuple
    index: tuple
    tail: tuple

    def nbytes(self, replicated=False):
        fan = 4 if replicated and self.layout == "4k" else 1
        return sum(x.numel() for x in self.main) + fan * sum(
            x.numel() for x in self.index + self.tail)

    def clone(self):
        """Independent buffers, e.g. for queueing or handing to a receiver."""
        return Packet(self.layout, *(tuple(x.clone() for x in seq)
                                    for seq in (self.main, self.index, self.tail)))


@dataclass(frozen=True)
class Geometry:
    pp: int
    pages: int
    window: int
    has_tail: bool

    @property
    def full(self):
        return 11 + self.pp

    @property
    def npages(self):
        return self.full * self.pages

    @property
    def n(self):
        return self.npages + (46 - self.full) * self.window

    @property
    def g(self):
        return self.npages // 4 + (46 - self.full) * ((self.window + 3) // 4)

    @property
    def ib(self):
        return 64 + 1032 * self.npages

    @property
    def nt(self):
        return 14 * self.full if self.has_tail else 0

    @property
    def main_min(self):
        return ((64 + 20 * self.n + 127) & ~127) + 2 * (192 * self.g + 64 * self.n) + 3072 * self.n

    def check_main(self, words, magic, actual=None):
        b = int(words[0])
        _require(list(words[1:5]) == [0, self.n, self.g, magic], "invalid main header")
        _require(self.main_min <= b <= self.main_min + 3072 * self.n and b % 16 == 0,
                 "invalid main length")
        _require(actual is None or actual == b, "main buffer length mismatch")
        return b

    def check_side(self, words):
        _require(list(words[:5]) == [0, SIDE, 4, self.npages, 4 * self.pp], "invalid DSA header")

    def check_tail(self, words, actual=None):
        b = int(words[0])
        _require(self.nt and list(words[1:5]) == [T11, self.nt, 4 * self.pp, 123],
                 "invalid T11 header")
        _require(64 + 356 * self.nt <= b <= 64 + 516 * self.nt and b % 4 == 0,
                 "invalid T11 length")
        _require(actual is None or actual == b, "T11 buffer length mismatch")
        return b


def _flat(t):
    return t.view(torch.uint8).view(-1)


def _headers(seq):
    # A single small readback per public call. Not part of the HIP-event microbench.
    return torch.stack([_flat(t)[:20] for t in seq]).cpu().numpy().view("<u4").tolist()


def _layers(shape, heads):
    for j in range(46 * shape.pp, 46 * shape.pp + 46):
        if j % 4 == 3:
            yield j, (shape.pages, 64, heads, 384)
        else:
            yield j, (shape.window, 2, 64, heads, 192)


def _rows(shape, layers, heads, h, logical_head, high):
    """Create one Row per logical page, including the short last SWA group."""
    tab = np.empty((shape.n, 8), dtype=np.int64)
    n = g = 0
    for (j, dims), t in zip(_layers(shape, heads), layers):
        size = dims[0]
        if not size:
            continue
        pos = np.arange(size, dtype=np.int64)
        stride = 384 if j % 4 == 3 else 192
        ptr = t.data_ptr() + 24576 * heads * pos + stride * h
        vptr = ptr + (192 if j % 4 == 3 else 64 * 192 * heads)
        group = (pos // 4) * 4
        row = tab[n:n + size]
        row[:, 0], row[:, 1] = ptr, vptr
        row[:, 2:4] = stride * heads
        row[:, 4], row[:, 5] = g + pos // 4, n + group
        row[:, 6] = np.minimum(4, size - group)
        row[:, 7] = 3 if logical_head in high[j] else 2
        n += size
        g += (size + 3) // 4
    _require((n, g) == (shape.n, shape.g), "incomplete layer list")
    return tab


def _native(path, entry):
    lib = ct.CDLL(str(path))
    ptr, integer = ct.c_void_p, ct.c_int
    launch = getattr(lib, entry)
    launch.argtypes = {"mix": [ptr, ptr, integer, integer, ptr],
                       "pd360": [ptr, integer, integer, ptr],
                       "pdchunk": [ptr, integer, integer, integer, integer, ptr]}[entry]
    launch.restype = integer
    if entry == "mix":
        lib.independent_completion_check.argtypes = []
        lib.independent_completion_check.restype = integer
    return lib, launch


class Step5Codec:
    """Fixed-shape 4K codec, or explicit long-context per-head variants.

    Construct under the destination HIP device and stream. One device per host
    thread. Public encode/decode operations block until outputs are ready.
    Input tensors must not be mutated concurrently. Use only trusted packets.
    """
    def __init__(self, lib_dir=None, *, mode="4k", pp=None, head=None, window=None, profile=None):
        _require(mode in ("4k", "full", "history", "suffix"), "unknown mode")
        self.mode = mode
        if mode == "4k":
            _require((pp, head, window, profile) == (None,) * 4, "4k uses both stages and all heads")
            self.layout = "4k"
            self.shapes = tuple(Geometry(p, 64, 9, True) for p in (0, 1))
            self.heads = tuple(range(4))
            profile = "standard"
            name, self.entry = "mxzd4c1", "mix"
        else:
            _require(type(pp) is int and pp in (0, 1) and type(head) is int and 0 <= head < 4,
                     "long mode requires pp=0/1 and head=0..3")
            _require(profile in ("one", "standard"), "choose the same profile on both endpoints")
            if mode == "suffix":
                _require(window in (8, 9) and type(window) is int, "suffix requires window=8 or 9")
            else:
                _require(window is None, "only suffix takes window")
                window = 9 if mode == "full" else 0
            pages = {"full": 2048, "history": 2044, "suffix": 4}[mode]
            self.shapes = (Geometry(pp, pages, window, mode != "history"),)
            self.heads = (head,)
            self.layout = f"128k/{mode}/pp{pp}/h{head}/w{window}/{profile}"
            name = self.entry = "pd360" if mode == "full" else "pdchunk"
        self.high = select_mask(HEADS, profile)
        self.fan = len(self.heads)
        self.magic = MAIN4 if self.fan == 4 else MAIN128
        self.frame_count = self.fan * len(self.shapes)
        _require(torch.version.hip and torch.cuda.is_available(), "a HIP PyTorch build and DCU are required")
        self.device = torch.device("cuda", torch.cuda.current_device())
        arch = getattr(torch.cuda.get_device_properties(self.device), "gcnArchName", "")
        _require(not arch or arch.split(":")[0] == "gfx936", f"expected gfx936, found {arch}")
        self.stream = torch.cuda.current_stream(self.device)
        self.thread = threading.get_ident()
        path = (Path(lib_dir) if lib_dir else ROOT / "native") / ("lib" + name + ".so")
        self.lib, self.launch = _native(path.resolve(strict=True), self.entry)

    def _context(self):
        _require(threading.get_ident() == self.thread and torch.cuda.current_device() == self.device.index
                 and torch.cuda.current_stream() == self.stream, "use the creating thread, DCU and stream")

    def _bytes(self, size):
        return torch.empty(size, device=self.device, dtype=torch.uint8)

    def _storage(self, x, what, *, dtypes=(torch.uint8,)):
        _require(isinstance(x, torch.Tensor) and x.dtype in dtypes and x.is_contiguous()
                 and x.device == self.device and x.data_ptr() % 16 == 0,
                 f"{what} must be contiguous and 16-byte aligned on {self.device}, dtype {dtypes}")

    def _check_parts(self, parts, heads, check_values=False):
        _require(isinstance(parts, Parts) and len(parts.layers) == 46 * len(self.shapes), "wrong layer count")
        fp = (torch.uint8, torch.float8_e4m3fn)
        rows = sum(s.full for s in self.shapes)
        shapes = (rows, self.shapes[0].pages, 8, 256)
        self._storage(parts.index, "index", dtypes=fp)
        _require(tuple(parts.index.shape) == shapes, f"expected index shape {shapes}")
        if self.shapes[0].has_tail:
            self._storage(parts.tail, "tail", dtypes=(torch.uint8, torch.bfloat16))
            _require(tuple(parts.tail.view(torch.uint8).shape) == (rows, 7168), "expected 7168 tail bytes per DSA layer")
        else:
            _require(parts.tail is None, "history does not contain a tail")
        flags = []
        for p, s in enumerate(self.shapes):
            for (j, dims), t in zip(_layers(s, heads), parts.layers[46*p:46*p+46]):
                if not dims[0]:
                    _require(t is None, f"history requires None for SWA layer {j}")
                    continue
                self._storage(t, f"layer {j}", dtypes=fp)
                _require(tuple(t.shape) == dims, f"layer {j}: expected {dims}")
                if check_values:
                    flags.append((_flat(t).bitwise_and(127) == 127).any())
        if check_values:
            flags.append((_flat(parts.index).bitwise_and(127) == 127).any())
            _require(not torch.stack(flags).any().item(), "FP8 E4M3FN input contains NaNs")

    def _output(self):
        n = sum(s.full for s in self.shapes)
        return Parts(tuple(self._bytes(dims) if dims[0] else None for s in self.shapes
                           for _, dims in _layers(s, 1)),
                     self._bytes((n, self.shapes[0].pages, 8, 256)),
                     self._bytes((n, 7168)) if self.shapes[0].has_tail else None)

    def _buffers(self):
        # Private K-table scratch sits past the main frame. Never send this section.
        capacity = {"4k": 17, "full": 161, "history": 161, "suffix": 9}[self.mode] << 20
        return Packet(self.layout, tuple(self._bytes(capacity) for _ in range(self.frame_count)),
                      tuple(self._bytes(s.ib) for s in self.shapes),
                      tuple(self._bytes(64 + 516*s.nt) for s in self.shapes if s.nt))

    def _slices(self, wire, receiving):
        _require(isinstance(wire, Packet) and wire.layout == self.layout, "incompatible codec layout")
        a, b, c = wire.main, wire.index, wire.tail
        _require((len(a), len(b), len(c)) == (self.frame_count, len(self.shapes),
                 sum(s.has_tail for s in self.shapes)), "incomplete packet")
        for x in a + b + c:
            self._storage(x, "wire")
            _require(x.ndim == 1 and x.numel() >= 64, "invalid wire buffer")
        hdr = _headers(a + b + c)
        main, tail = [], []
        for p, s in enumerate(self.shapes):
            for h in range(self.fan):
                i = p * self.fan + h
                mb = s.check_main(hdr[i], self.magic, a[i].numel() if receiving else None)
                main.append(a[i][:mb])
            _require(b[p].numel() == s.ib, "DSA buffer length mismatch")
            s.check_side(hdr[len(a) + p])
            if s.nt:
                tb = s.check_tail(hdr[len(a) + len(b) + p], c[p].numel() if receiving else None)
                tail.append(c[p][:tb])
        return Packet(self.layout, tuple(main), b, tuple(tail))

    def _jobs(self, instances, wire, rx):
        # Each descriptor table contains 4 x 80 bytes and 4 x 32 tail bytes.
        # The long-context kernels use just entry zero, with tail at byte 320.
        err = torch.zeros(self.frame_count, device=self.device, dtype=torch.int32)
        keep = [instances, wire, err]
        tables = []
        for p, s in enumerate(self.shapes):
            block = np.zeros(56, np.int64)
            first = sum(u.full for u in self.shapes[:p])
            for h, logical_head in enumerate(self.heads):
                i = p*self.fan + h
                parts = instances[h if rx else 0]
                layers = parts.layers[46*p:46*p+46]
                tab = _rows(s, layers, 1 if rx else self.fan, 0 if rx else h, logical_head, self.high)
                rows = torch.as_tensor(tab, device=self.device)
                index = parts.index[first:first+s.full]
                ids = torch.as_tensor(index.data_ptr() + np.arange(s.npages, dtype=np.int64)*2048,
                                      device=self.device)
                keep.extend((rows, ids))
                # Only send+pg or recv+dest are consumed in one invocation.
                mb = wire.main[i].numel() if rx else 0
                block[h*10:h*10+10] = [
                    rows.data_ptr(), rows.data_ptr(), wire.main[i].data_ptr(),
                    ids.data_ptr(), ids.data_ptr(), wire.index[p].data_ptr(), err.data_ptr() + 4*i,
                    s.n + (s.g << 32), s.npages + ((4*s.pp) << 32), mb + (s.ib << 32)]
                if s.nt:
                    addr = parts.tail[first:first+s.full].data_ptr()
                    block[40+4*h:44+4*h] = [addr, addr, wire.tail[p].data_ptr(),
                                             wire.tail[p].numel() if rx else 0]
            tables.append(torch.as_tensor(block, device=self.device))
        return _Call(self, tables, err, keep, rx)

    def encode(self, parts: Parts, *, check_values=True) -> Packet:
        """Encode fixed-layout data; returns a packet with exact lengths, no scratch bytes."""
        self._context()
        self._check_parts(parts, self.fan, check_values)
        wire = self._buffers()
        call = self._jobs((parts,), wire, False)
        call.submit()
        call.check()
        return self._slices(wire, False)

    def decode(self, packet: Packet) -> tuple[Parts, ...]:
        """Restore one Parts per head. Each index and T11 replica is materialized."""
        self._context()
        self._slices(packet, True)
        dest = tuple(self._output() for _ in self.heads)
        call = self._jobs(dest, packet, True)
        call.submit()
        call.check()
        return dest


class _Call:
    """Internal fixed-address replay. Do not reuse with resized or mutated inputs."""
    def __init__(self, codec, tables, err, keep, rx):
        self.codec, self.tables, self.err, self.keep, self.rx = codec, tables, err, keep, rx
        s = codec.shapes[0]
        args = [t.data_ptr() for t in tables]
        args += [1 if codec.entry == "mix" else s.pp, int(rx)]
        if codec.entry == "pdchunk":
            args += [int(s.has_tail), s.window]
        self.args = (*args, codec.stream.cuda_stream)

    def submit(self):
        rc = self.codec.launch(*self.args)
        if rc:
            self.codec.stream.synchronize()
            raise RuntimeError(f"{self.codec.entry} returned HIP error {rc}")

    def check(self):
        self.codec.stream.synchronize()
        if self.rx and self.codec.entry == "mix":
            rc = self.codec.lib.independent_completion_check()
            if rc:
                raise RuntimeError(f"secondary stream incomplete, status {rc}")
        status = self.err.tolist()
        if any(status):
            raise RuntimeError(f"codec error words {status}")
