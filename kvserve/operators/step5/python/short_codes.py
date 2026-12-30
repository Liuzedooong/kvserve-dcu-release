"""Optional reversible directory/DSA coding for a *history* packet only.

No network envelope, cache ownership or prefix reference logic lives here.
The compact in-process representation retains both 64-byte headers. It is
deliberately not the P/D transfer protocol. Operate on trusted data only.
"""
from dataclasses import dataclass
from pathlib import Path
import ctypes as ct
import torch

from step5_codec import Packet, ROOT, _require

META, AUX, INDEX, SLOT = (x << 20 for x in (118, 124, 161, 192))


@dataclass(frozen=True)
class ShortPacket:
    layout: str
    version: str
    original_main: int
    wm: int
    wi: int
    main: torch.Tensor
    index: torch.Tensor

    def nbytes(self):
        return self.main.numel() + self.index.numel()


class ShortCodes:
    """One history shard on one device. Match the version at both ends."""
    def __init__(self, codec, *, version="h88", lib_dir=None):
        _require(codec.mode == "history", "only the 2044-page history is eligible")
        _require(version in ("w27", "h88"), "unknown directory version")
        self.codec, self.version, self.s = codec, version, codec.shapes[0]
        self.path = Path(lib_dir).resolve() if lib_dir is not None else Path(codec.lib._name).parent
        self.lib = {}
        n = self.s.npages
        self.p, self.m = (64 + 20*n + 127) & ~127, 128 * (n + 3*(n//4))
        self.q, self.j = 64 + 8*n, 1024*n

    def _invoke(self, slot, mode, rx, wm=0, wi=0):
        name = "squeeze88" if self.version == "h88" and (mode & 2) else "squeeze"
        if name not in self.lib:
            filename = "liblc78.so" if name == "squeeze88" else "libsqueeze.so"
            f = getattr(ct.CDLL(str(self.path / filename)), name)
            f.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_uint, ct.c_uint,
                          ct.c_void_p, ct.c_void_p]
            f.restype = ct.c_int
            self.lib[name] = f
        status = torch.zeros(1, dtype=torch.int32, device=slot.device)
        rc = self.lib[name](slot.data_ptr(), self.s.pp, mode, int(rx), wm, wi, status.data_ptr(),
                            self.codec.stream.cuda_stream)
        self.codec.stream.synchronize()
        if rc or status.item():
            raise RuntimeError(f"{name} error: HIP={rc} status={status.item()}")

    def compact(self, packet: Packet) -> ShortPacket:
        self.codec._context()
        self.codec._slices(packet, True)
        main, index = packet.main[0], packet.index[0]
        n = main.numel()
        if n > META:
            return ShortPacket(packet.layout, self.version, n, 0, 0, main, index)
        slot = self.codec._bytes(SLOT)
        slot[:n].copy_(main)
        slot[INDEX:INDEX+index.numel()].copy_(index)
        self._invoke(slot, 3, False)
        words = slot.view(torch.int32)
        ma, ia = [4*int(x) for x in (words[META//4].item(), words[AUX//4].item())]
        _require(0 < ma <= AUX-META and 0 < ia <= (152 << 20)-AUX, "invalid short lengths")
        wm, wi = ma - (self.p-128), ia
        _require(wm > self.m // 32, "invalid meta tile count")
        if wm >= self.m:
            wm = 0
        if wi >= self.j:
            wi = 0
        if wm:
            main = torch.cat((main[:128],slot[META:META+ma],main[self.p+self.m:]))
        if wi:
            index = torch.cat((index[:self.q],slot[AUX:AUX+wi]))
        self.codec.stream.synchronize()
        return ShortPacket(packet.layout, self.version, n, wm, wi, main, index)

    def expand(self, short: ShortPacket) -> Packet:
        self.codec._context()
        _require(isinstance(short, ShortPacket) and short.version == self.version and
                 short.layout == self.codec.layout, "incompatible short-code descriptor")
        n, wm, wi = short.original_main, short.wm, short.wi
        for v in (n,wm,wi):
            _require(type(v) is int and v >= 0 and v % 4 == 0, "bad short byte count")
        _require(self.s.main_min <= n <= self.s.main_min + 3072*self.s.n and n % 16 == 0,
                 "main length outside geometry")
        _require(not (wi or wm) or n <= META, "history exceeds short-code scratch boundary")
        _require(not wm or self.m//32 < wm < self.m and wm+self.p-128 <= AUX-META, "bad main directory length")
        _require(not wi or self.j//64 < wi < self.j, "bad index directory length")
        for x, length in ((short.main, n-self.m+wm if wm else n),
                          (short.index, self.q+wi if wi else self.q+self.j)):
            self.codec._storage(x, "short wire")
            _require(x.ndim == 1 and x.numel() == length, "short wire size mismatch")
        main, index = short.main, short.index
        if wm or wi:
            slot = self.codec._bytes(SLOT)
            if wm:
                ma = wm+self.p-128
                slot[:128].copy_(main[:128])
                slot[META:META+ma].copy_(main[128:128+ma])
                slot[self.p+self.m:n].copy_(main[128+ma:])
            if wi:
                slot[INDEX:INDEX+self.q].copy_(index[:self.q])
                slot[AUX:AUX+wi].copy_(index[self.q:])
            self._invoke(slot, int(bool(wm)) + 2*int(bool(wi)), True, wm, wi)
            if wm:
                main = slot[:n].clone()
            if wi:
                index = slot[INDEX:INDEX+self.s.ib].clone()
        packet = Packet(self.codec.layout, (main,), (index,), ())
        return self.codec._slices(packet, True)
