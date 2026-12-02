"""Experimental Qwen GDN temporal-state codec for matched Mooncake P/D workers."""
import logging
import math
import os
import threading
import time

import torch
import triton
import triton.language as tl

from qwen_kv_tune import GDN_TILE, active, gdn_compact_bits

log = logging.getLogger(__name__)
GROUP = 128


@triton.jit
def _pack(state, wire, scales, slot, slot_stride: tl.constexpr,
          layer_stride: tl.constexpr, groups: tl.constexpr, row_bytes: tl.constexpr,
          headers, room, fused: tl.constexpr):
    group, layer = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, 64)
    src = layer * layer_stride + slot * slot_stride + group * 128 + 2 * lane
    even, odd = tl.load(state + src), tl.load(state + src + 1)
    peak = tl.max(tl.maximum(tl.abs(even), tl.abs(odd)), 0)
    scale = tl.where(peak > 0.0, peak / 7.0, 1.0)
    even, odd = even / scale, odd / scale
    low = tl.maximum(-7, tl.minimum(7, tl.where(even < 0, -tl.floor(-even + 0.5), tl.floor(even + 0.5)))).to(tl.int32) + 8
    high = tl.maximum(-7, tl.minimum(7, tl.where(odd < 0, -tl.floor(-odd + 0.5), tl.floor(odd + 0.5)))).to(tl.int32) + 8
    if fused and group == 0:
        tl.store(headers + layer * (row_bytes // 8), room)
    tl.store(scales + layer * (row_bytes // 4) + 2 + group, scale)
    tl.store(wire + layer * row_bytes + 8 + 4 * groups + 64 * group + lane,
             (low | (high << 4)).to(tl.uint8))


@triton.jit
def _unpack(state, wire, scales, slot, slot_stride: tl.constexpr,
            layer_stride: tl.constexpr, groups: tl.constexpr, row_bytes: tl.constexpr,
          headers, room, fused: tl.constexpr):
    group, layer = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, 64)
    scale = tl.load(scales + layer * (row_bytes // 4) + 2 + group)
    packed = tl.load(wire + layer * row_bytes + 8 + 4 * groups + 64 * group + lane).to(tl.int32)
    dst = layer * layer_stride + slot * slot_stride + group * 128 + 2 * lane
    valid = True
    if fused:
        valid = tl.load(headers + layer * (row_bytes // 8)) == room
    tl.store(state + dst, ((packed & 15) - 8).to(tl.float32) * scale, valid)
    tl.store(state + dst + 1, ((packed >> 4) - 8).to(tl.float32) * scale, valid)


@triton.jit
def _pack_tiled(state, wire, scales, slot, slot_stride: tl.constexpr,
                layer_stride: tl.constexpr, groups: tl.constexpr, row_bytes: tl.constexpr,
                headers, room, tile: tl.constexpr):
    block, layer = tl.program_id(0), tl.program_id(1)
    group = block * tile + tl.arange(0, tile)
    pair = tl.arange(0, 64)
    column = tl.arange(0, 128)
    offset = layer * layer_stride + slot * slot_stride
    x = tl.load(state + offset + group[:, None] * 128 + column[None, :], group[:, None] < groups, 0)
    even, odd = tl.split(tl.reshape(x, (tile, 64, 2)))
    peak = tl.max(tl.maximum(tl.abs(even), tl.abs(odd)), 1)
    scale = tl.where(peak > 0.0, peak / 7.0, 1.0)
    even, odd = even / scale[:, None], odd / scale[:, None]
    low = tl.maximum(-7, tl.minimum(7, tl.where(even < 0, -tl.floor(-even + 0.5), tl.floor(even + 0.5)))).to(tl.int32) + 8
    high = tl.maximum(-7, tl.minimum(7, tl.where(odd < 0, -tl.floor(-odd + 0.5), tl.floor(odd + 0.5)))).to(tl.int32) + 8
    if block == 0:
        tl.store(headers + layer * (row_bytes // 8), room)
    tl.store(scales + layer * (row_bytes // 4) + 2 + group, scale, group < groups)
    dst = layer * row_bytes + 8 + 4 * groups + group[:, None] * 64 + pair[None, :]
    tl.store(wire + dst, (low | (high << 4)).to(tl.uint8), group[:, None] < groups)


@triton.jit
def _unpack_tiled(state, wire, scales, slot, slot_stride: tl.constexpr,
                  layer_stride: tl.constexpr, groups: tl.constexpr, row_bytes: tl.constexpr,
                  headers, room, tile: tl.constexpr):
    block, layer = tl.program_id(0), tl.program_id(1)
    group = block * tile + tl.arange(0, tile)
    pair = tl.arange(0, 64)
    column = tl.arange(0, 128)
    valid_room = tl.load(headers + layer * (row_bytes // 8)) == room
    if valid_room:
        scale = tl.load(scales + layer * (row_bytes // 4) + 2 + group, group < groups, 0)
        src = layer * row_bytes + 8 + 4 * groups + group[:, None] * 64 + pair[None, :]
        packed = tl.load(wire + src, group[:, None] < groups, 0).to(tl.int32)
        even = ((packed & 15) - 8).to(tl.float32) * scale[:, None]
        odd = ((packed >> 4) - 8).to(tl.float32) * scale[:, None]
        expanded = tl.reshape(tl.join(even, odd), (tile, 128))
        offset = layer * layer_stride + slot * slot_stride
        tl.store(state + offset + group[:, None] * 128 + column[None, :], expanded, group[:, None] < groups)


def _launch_tiled(kernel, state, wire, groups, row_bytes, slot, room, tile, warps):
    kernel[(triton.cdiv(groups, tile), state.shape[0])](
        state, wire, wire.view(torch.float32), slot, state.stride(1), state.stride(0),
        groups, row_bytes, wire.view(torch.int64), room, tile, num_warps=warps,
    )



@triton.jit
def _gather_packets(state_bytes, wire, slots, slot_stride: tl.constexpr,
                    layer_stride: tl.constexpr, row_bytes: tl.constexpr,
                    layers: tl.constexpr, block: tl.constexpr):
    layer, b = tl.program_id(1), tl.program_id(2)
    x = tl.program_id(0) * block + tl.arange(0, block)
    slot = tl.load(slots + b).to(tl.int64)
    packet = tl.load(state_bytes + layer * layer_stride + slot * slot_stride + x,
                     x < row_bytes, other=0)
    tl.store(wire + (b * layers + layer) * row_bytes + x, packet, x < row_bytes)


@triton.jit
def _restore_packets(state, wire, scales, headers, slots, rooms, valid,
                     slot_stride: tl.constexpr, layer_stride: tl.constexpr,
                     layers: tl.constexpr, groups: tl.constexpr, row_bytes: tl.constexpr,
                     tile: tl.constexpr):
    block, layer, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    packet = b * layers + layer
    is_valid = tl.load(headers + packet * (row_bytes // 8)) == tl.load(rooms + b)
    if block == 0:
        tl.store(valid + packet, is_valid)
    if is_valid:
        group = block * tile + tl.arange(0, tile)
        pair = tl.arange(0, 64)
        column = tl.arange(0, 128)
        scale = tl.load(scales + packet * (row_bytes // 4) + 2 + group, group < groups, 0)
        source = packet * row_bytes + 8 + 4 * groups + group[:, None] * 64 + pair[None, :]
        packed = tl.load(wire + source, group[:, None] < groups, 0).to(tl.int32)
        even = ((packed & 15) - 8).to(tl.float32) * scale[:, None]
        odd = ((packed >> 4) - 8).to(tl.float32) * scale[:, None]
        values = tl.reshape(tl.join(even, odd), (tile, 128))
        slot = tl.load(slots + b).to(tl.int64)
        dest = layer * layer_stride + slot * slot_stride
        tl.store(state + dest + group[:, None] * 128 + column[None, :],
                 values, group[:, None] < groups)


@triton.jit
def _compact_pack(state, wire, scales, headers, slot, room,
                  slot_stride: tl.constexpr, layer_stride: tl.constexpr,
                  groups: tl.constexpr, row_bytes: tl.constexpr,
                  bits: tl.constexpr, tile: tl.constexpr):
    block, layer = tl.program_id(0), tl.program_id(1)
    group = block * tile + tl.arange(0, tile)
    col = tl.arange(0, 128)
    index = layer * layer_stride + slot * slot_stride + group[:, None] * 128 + col[None, :]
    value = tl.load(state + index, group[:, None] < groups, other=0)
    peak = tl.max(tl.abs(value), 1)
    limit = (1 << (bits - 1)) - 1
    bias = 1 << (bits - 1)
    scale = tl.where(peak > 0.0, peak / limit, 1.0)
    norm = value / scale[:, None]
    code = tl.maximum(-limit, tl.minimum(limit,
        tl.where(norm < 0, -tl.floor(-norm + 0.5), tl.floor(norm + 0.5)))).to(tl.int32) + bias
    code = code.to(tl.uint32)
    if block == 0:
        tl.store(headers + layer * (row_bytes // 8), room)
    tl.store(scales + layer * (row_bytes // 2) + 4 + group,
             scale.to(tl.bfloat16), group < groups)
    dst = wire + layer * row_bytes + 8 + groups * 2 + group[:, None] * (16 * bits)
    if bits == 4:
        even, odd = tl.split(tl.reshape(code, (tile, 64, 2)))
        tl.store(dst + tl.arange(0, 64)[None, :], even | (odd << 4), group[:, None] < groups)
    else:
        packet = tl.sum(tl.reshape(code, (tile, 16, 8)) << (3 * tl.arange(0, 8)[None, None, :]), 2)
        ptr = dst + tl.arange(0, 16)[None, :] * 3
        tl.store(ptr, packet, group[:, None] < groups)
        tl.store(ptr + 1, packet >> 8, group[:, None] < groups)
        tl.store(ptr + 2, packet >> 16, group[:, None] < groups)


@triton.jit
def _compact_unpack(state, wire, scales, headers, slot, room,
                    slot_stride: tl.constexpr, layer_stride: tl.constexpr,
                    groups: tl.constexpr, row_bytes: tl.constexpr,
                    bits: tl.constexpr, tile: tl.constexpr):
    block, layer = tl.program_id(0), tl.program_id(1)
    if tl.load(headers + layer * (row_bytes // 8)) == room:
        group = block * tile + tl.arange(0, tile)
        col = tl.arange(0, 128)
        scale = tl.load(scales + layer * (row_bytes // 2) + 4 + group,
                        group < groups, other=0).to(tl.float32)
        src = wire + layer * row_bytes + 8 + groups * 2 + group[:, None] * (16 * bits)
        if bits == 4:
            packet = tl.load(src + col[None, :] // 2, group[:, None] < groups, other=0).to(tl.uint32)
            code = (packet >> ((col[None, :] % 2) * 4)) & 15
        else:
            ptr = src + (col[None, :] // 8) * 3
            lo = tl.load(ptr, group[:, None] < groups, other=0).to(tl.uint32)
            middle = tl.load(ptr + 1, group[:, None] < groups, other=0).to(tl.uint32)
            hi = tl.load(ptr + 2, group[:, None] < groups, other=0).to(tl.uint32)
            code = ((lo | (middle << 8) | (hi << 16)) >> ((col[None, :] % 8) * 3)) & 7
        restored = (code.to(tl.int32) - (1 << (bits - 1))).to(tl.float32) * scale[:, None]
        dest = layer * layer_stride + slot * slot_stride + group[:, None] * 128 + col[None, :]
        tl.store(state + dest, restored, group[:, None] < groups)


class StateCodec:
    def __init__(self, temporal, pointers, conv=None):
        if temporal.ndim != 5 or temporal.dtype != torch.float32 or not temporal.is_cuda:
            raise ValueError("INT4 trial requires a five-dimensional FP32 DCU GDN temporal cache")
        elements = math.prod(temporal.shape[2:])
        if elements % GROUP or temporal.stride(1) != elements or not temporal[0, 0].is_contiguous():
            raise ValueError(f"Unsupported GDN slot strides for INT4: {temporal.stride()}")
        self.state = temporal
        self.layers, self.slots = temporal.shape[:2]
        self.slot_bytes = elements * temporal.element_size()
        self.groups = elements // GROUP
        self.row_bytes = triton.cdiv(8 + 68 * self.groups, 8) * 8
        if self.row_bytes >= self.slot_bytes:
            raise ValueError("INT4 packet does not fit into a native temporal slot")
        self.layer_for_pointer = {temporal[i].data_ptr(): i for i in range(self.layers)}
        if not self.layer_for_pointer.keys() <= set(pointers):
            raise ValueError("Registered Mooncake state does not match the temporal pool")
        self.lock = threading.Lock()
        self.wire = None
        self.batch_enabled = os.environ.get("QWEN_KV_TUNE_AB") == "1"
        self.batch_wire = None
        self.compact_wires = {}
        self.stream = torch.cuda.Stream(device=temporal.device)
        self.native130=None
        if os.environ.get("KVSERVE_PD_GDN130")=="1":
            from qwen_gdn130 import PDGDN130, PDGDNFull130
            self.native130=PDGDN130(self.state,self.stream,self.groups,self.row_bytes)
            log.info("GDN130_PD_READY shape=%s groups=%d room_header=preserved",list(temporal.shape),self.groups)

        self.conv=None
        if conv is not None:
            if len(conv)!=1:raise ValueError('Expected one GDN conv tensor')
            t=conv[0]
            if t.dtype!=torch.bfloat16 or t.shape[:2]!=temporal.shape[:2] or not t[0,0].is_contiguous():raise ValueError('Conv layout')
            count=t[0,0].numel()
            if count%128:raise ValueError('Conv group128')
            self.conv=t;self.conv_slot_bytes=t[0,0].nbytes
            self.conv_map={t[i].data_ptr():i for i in range(self.layers)}
            if not self.conv_map.keys()<=set(pointers):raise ValueError('Conv registration')
            self.conv_wire=torch.empty((self.layers,8+count//128*68),device=t.device,dtype=torch.uint8)
            self.conv_native=PDGDN130(t,self.stream,count//128,self.conv_wire.shape[1])
            self.full_native=PDGDNFull130(self.native130,self.conv_native)
            log.info('GDN_CONV130_READY layers=%d raw_bytes=%d wire_bytes=%d',self.layers,self.layers*self.conv_slot_bytes,self.conv_wire.nbytes)

    @staticmethod
    def mode(room):
        # The experiment reserves three request ID ranges in the same TP2 job.
        return (room % 512) // 128

    def _stream(self, mode):
        return self.stream if mode else torch.cuda.current_stream(self.state.device)

    def _wait(self, mode, stream):
        if mode:
            stream.synchronize()
        else:
            torch.cuda.synchronize(self.state.device)

    def _allocate(self):
        self.wire = torch.empty(
            (self.layers, self.row_bytes), device=self.state.device, dtype=torch.uint8
        )

    def _buffer(self, bits):
        if not bits:
            if self.wire is None:
                self._allocate()
            return self.wire
        if bits not in self.compact_wires:
            row_bytes = triton.cdiv(8 + (2 + 16 * bits) * self.groups, 8) * 8
            self.compact_wires[bits] = torch.empty((self.layers, row_bytes),
                                                 device=self.state.device, dtype=torch.uint8)
        return self.compact_wires[bits]

    def _compact(self, kernel, wire, slot, room, bits):
        kernel[(triton.cdiv(self.groups, 8), self.layers)](
            self.state, wire, wire.view(torch.bfloat16), wire.view(torch.int64), slot, room,
            self.state.stride(1), self.state.stride(0), self.groups, wire.shape[1],
            bits, 8, num_warps=2,
        )

    def _check_slot(self, slot):
        if not 0 < slot < self.slots:
            raise ValueError(f"Unexpected GDN state slot: {slot}")

    def _launch(self, kernel, slot, room, fused=False):
        if self.native130 is not None and fused:
            self.native130.run(self.wire,slot,room,kernel is _pack)
            return
        if fused and self.layers == 36 and self.groups == 3072 and active(room, GDN_TILE):
            _launch_tiled(_pack_tiled if kernel is _pack else _unpack_tiled,
                          self.state, self.wire, self.groups, self.row_bytes,
                          slot, room, tile=8, warps=2)
            return
        kernel[(self.groups, self.layers)](
            self.state, self.wire, self.wire.view(torch.float32), slot,
            self.state.stride(1), self.state.stride(0), self.groups, self.row_bytes,
            self.wire.view(torch.int64), room, fused, num_warps=1,
        )

    def send(self, manager, req, pairs, src_ptrs, item_lens, dst_ptrs, src_slot, dst_slot):
        self._check_slot(src_slot)
        if dst_slot <= 0:
            raise ValueError(f"Unexpected remote GDN state slot: {dst_slot}")
        mode = self.mode(req.room)
        bits = gdn_compact_bits(req.room) if mode == 2 else 0
        with self.lock, torch.cuda.device(self.state.device), torch.cuda.stream(self._stream(mode)):
            needs_registration = (bits not in self.compact_wires) if bits else self.wire is None
            wire = self._buffer(bits)
            if needs_registration:
                result = manager.engine.batch_register([wire.data_ptr()]+([self.conv_wire.data_ptr()] if self.conv is not None else []), [wire.nbytes]+([self.conv_wire.nbytes] if self.conv is not None else []))
                if result not in (None, 0):
                    raise RuntimeError(f"INT4 staging registration failed: {result}")
            begin = time.perf_counter()
            if self.conv is not None:
                if mode!=2 or bits:raise ValueError('Full GDN requires native INT4 room mode')
                self.full_native.run(wire,self.conv_wire,src_slot,req.room,True)
            elif bits:
                self._compact(_compact_pack, wire, src_slot, req.room, bits)
            else:
                if mode != 2:
                    wire[:, :8].view(torch.int64).fill_(req.room)
                self._launch(_pack, src_slot, req.room, fused=mode == 2)
            self._wait(mode, self._stream(mode))
            if self.conv is not None:
                if mode!=2 or bits:raise ValueError("Full GDN requires native INT4 room mode")
                # recurrent and conv were submitted together above
                log.info("GDN_CONV130_SEND room=%d raw_bytes=%d wire_bytes=%d",req.room,self.layers*self.conv_slot_bytes,self.conv_wire.nbytes)
            packed_at = time.perf_counter()
            blocks = []
            encoded_layers = set()
            for i, j in pairs:
                ptr, length = src_ptrs[i], item_lens[i]
                dst = dst_ptrs[j] + length * dst_slot
                if ptr in self.layer_for_pointer:
                    layer = self.layer_for_pointer[ptr]
                    if length != self.slot_bytes or layer in encoded_layers:
                        raise ValueError("Inconsistent temporal transfer geometry")
                    row_bytes = wire.shape[1]
                    blocks.append((wire.data_ptr() + layer * row_bytes, dst, row_bytes))
                    encoded_layers.add(layer)
                elif self.conv is not None and ptr in self.conv_map:
                    if length!=self.conv_slot_bytes:raise ValueError("Conv slot size")
                    layer=self.conv_map[ptr]
                    blocks.append((self.conv_wire[layer].data_ptr(),dst,self.conv_wire.shape[1]))
                else:
                    blocks.append((ptr + length * src_slot, dst, length))
            if len(encoded_layers) != self.layers:
                raise ValueError("Incomplete temporal transfer")
            status = manager._transfer_data(req.mooncake_session_id, blocks, req.room, "gdn_int4")
            log.info("GDN_INT4_SEND room=%d layers=%d temporal_raw=%d temporal_wire=%d "
                     "state_wire=%d pack_ms=%.3f rdma_ms=%.3f status=%s mode=%d compact_bits=%d",
                     req.room, self.layers, self.layers * self.slot_bytes,
                     wire.nbytes, sum(block[2] for block in blocks),
                     (packed_at - begin) * 1e3, (time.perf_counter() - packed_at) * 1e3, status, mode, bits)
            return status

    def restore_many(self, pending):
        if self.conv is not None:
            raise ValueError("Batched recurrent-only restore cannot commit a compressed conv state")
        count = len(pending)
        if not 2 <= count <= 4 or len({slot for slot, _ in pending}) != count:
            raise ValueError("Expected two to four distinct GDN destinations")
        for slot, _ in pending:
            self._check_slot(slot)
        begin = time.perf_counter()
        with self.lock, torch.cuda.device(self.state.device), torch.cuda.stream(self.stream):
            if self.batch_wire is None:
                self.batch_wire = torch.empty((4, self.layers, self.row_bytes),
                                              dtype=torch.uint8, device=self.state.device)
            wire = self.batch_wire[:count]
            slots, rooms = zip(*pending)
            args = torch.tensor([slots, rooms], dtype=torch.int64, device=self.state.device)
            valid = torch.empty((count, self.layers), dtype=torch.uint8, device=self.state.device)
            raw = self.state.view(torch.uint8)
            _gather_packets[(triton.cdiv(self.row_bytes, 1024), self.layers, count)](
                raw, wire, args[0], raw.stride(1), raw.stride(0), self.row_bytes,
                self.layers, 1024, num_warps=4,
            )
            _restore_packets[(triton.cdiv(self.groups, 8), self.layers, count)](
                self.state, wire, wire.view(torch.float32), wire.view(torch.int64),
                args[0], args[1], valid, self.state.stride(1), self.state.stride(0),
                self.layers, self.groups, self.row_bytes, 8, num_warps=2,
            )
            result = valid.all(dim=1).tolist()
        log.info("QWEN_GDN_RESTORE_BATCH rooms=%s count=%d elapsed_ms=%.3f",
                 ",".join(map(str, rooms)), count, (time.perf_counter() - begin) * 1e3)
        return result

    def restore(self, slot, room):
        self._check_slot(slot)
        mode = self.mode(room)
        with self.lock, torch.cuda.device(self.state.device), torch.cuda.stream(self._stream(mode)):
            begin = time.perf_counter()
            bits = gdn_compact_bits(room) if mode == 2 else 0
            wire = self._buffer(bits)
            state_bytes = self.state.view(torch.uint8)
            landing = state_bytes.as_strided(
                wire.shape, (state_bytes.stride(0), 1),
                state_bytes.storage_offset() + slot * state_bytes.stride(1),
            )
            wire.copy_(landing)
            if self.conv is not None:
                raw=self.conv.view(torch.uint8)
                landing_conv=raw.as_strided(self.conv_wire.shape,(raw.stride(0),1),raw.storage_offset()+slot*raw.stride(1))
                self.conv_wire.copy_(landing_conv)
                self.full_native.run(wire,self.conv_wire,slot,room,False)
                log.info('GDN_CONV130_RESTORE room=%d wire_bytes=%d full_graph=1',room,self.conv_wire.nbytes)
                log.info('GDN_INT4_RESTORE room=%d layers=%d temporal_wire=%d unpack_ms=%.3f mode=%d native130=1 conv130=1 full_graph=1',room,self.layers,wire.nbytes,(time.perf_counter()-begin)*1000,mode)
                return
            if self.native130 is not None and mode==2 and not bits:
                self.native130.run(wire,slot,room,False)
                log.info("GDN_INT4_RESTORE room=%d layers=%d temporal_wire=%d unpack_ms=%.3f mode=%d native130=1",room,self.layers,wire.nbytes,(time.perf_counter()-begin)*1e3,mode)
                return
            headers = wire[:, :8].view(torch.int64)
            if bits:
                self._compact(_compact_unpack, wire, slot, room, bits)
            elif mode == 2:
                # The unpack kernel checks each header before writing its layer.
                # A single host read after the kernel checks all layers and
                # fences the writeback before Decode admits the request.
                self._launch(_unpack, slot, room, fused=True)
            if not (headers == room).all().item():
                raise RuntimeError(f"Missing or stale GDN INT4 packet for room={room}")
            if mode != 2:
                self._launch(_unpack, slot, room)
                self._wait(mode, self._stream(mode))
            log.info("GDN_INT4_RESTORE room=%d layers=%d temporal_wire=%d unpack_ms=%.3f mode=%d compact_bits=%d",
                     room, self.layers, wire.nbytes, (time.perf_counter() - begin) * 1e3, mode, bits)
