"""Adapt the validated HCU Store wrapper to the KVServe paged operator runtime.

Only the codec path is replaced; Mooncake ownership, PUT/GET and miss semantics
remain within the native Store adapter.
"""
from pathlib import Path
import sys


def patch(text):
    def replace(before, after):
        nonlocal text
        if text.count(before) != 1:
            raise ValueError(f"ambiguous Store patch context: {before!r}")
        text = text.replace(before, after)

    replace('        self.encode_backend = "original"\n        self.fused_encoder = None\n',
            '        self.encode_backend = "original"\n        self.fused_encoder = None\n        self.dcu_runtime = None\n')
    start = text.index("        # Only page geometries validated by the fused prototype")
    end = text.index("        if self.trace_requests:", start)
    text = text[:start] + '''        if self.mode in ("int4", "int8", "mixhq4", "mixhq4plain"):
            from kvserve_v1.compression.runtime.dcu import create_paged_runtime
            if (self.requested_encode_backend != "fused"
                    or self.requested_restore_backend != "paged"
                    or (self.mode == "int4" and not self.native_submit_requested)
                    or (self.mode != "int4" and self.native_submit_requested)):
                raise ValueError("KVServe operator profile requires matching encode and restore backends")
            self.dcu_runtime = create_paged_runtime(
                self.operator_profile, self.tensor_pages, self.wire,
                self.stream, self.batch_size,
                native=self.mode == "int4", receive_stride=self.get_stride)
            if self.dcu_runtime.payload_bytes != self.payload_bytes:
                raise ValueError("Store and KVServe payload sizes differ")
            self.fused_encoder = self.dcu_runtime.encoder
            self.paged_restore = getattr(self.dcu_runtime, "restore", None)
            self.fused_vectors = self.dcu_runtime.vectors
            self.native_plan = self.dcu_runtime.native_plan
            self.encode_backend = "fused"
            self._event("kvserve_runtime", codec_format=self.dcu_runtime.format,
                        encode_backend=("fused_native" if self.mode == "int4" else
                                        "portable_int8" if self.mode == "int8" else "composable_hip"),
                        restore_backend="paged")
''' + text[end:]
    start = text.index('                native_status = "disabled"')
    end = text.index('                submitted = time.perf_counter_ns()', start)
    text = text[:start] + '''                encoded = self.dcu_runtime.encode_vectors(addrs, sizes, base, limit)
                native_status = ("native" if self.mode == "int4" else
                                 "portable_int8" if self.mode == "int8" else "composable_hip")
                validated = None
''' + text[end:]
    replace('                submitted = time.perf_counter_ns()\n                self.stream.synchronize()',
            '                submitted = time.perf_counter_ns()\n                encoded.event.synchronize()')
    replace('''                if self.paged_restore is not None:
                    entries = [(slot, target) for slot, target in enumerate(target_blocks) if hits[slot]]''',
            '''                if self.mode in ("int8", "mixhq4", "mixhq4plain") and self.dcu_runtime is not None:
                    entries = [(slot, target) for slot, target in enumerate(target_blocks) if hits[slot]]
                    if entries:
                        with torch.cuda.stream(self.stream):
                            if self.host_wire is not None:
                                h2d_bytes = (limit-base) * self.payload_bytes
                                self.wire.view(-1)[:h2d_bytes].copy_(
                                    self.host_wire[:h2d_bytes], non_blocking=True)
                            self.dcu_runtime.decode(entries).synchronize()
                elif self.paged_restore is not None:
                    entries = [(slot, target) for slot, target in enumerate(target_blocks) if hits[slot]]''')
    replace('''                        self.paged_restore.restore(self.wire, stride, entries, self.stream)
                    if entries:
                        self.stream.synchronize()''',
            '''                    if entries:
                        self.dcu_runtime.decode(entries).synchronize()''')
    replace('''                if self.fused_encoder is not None:
                    self.fused_encoder.close()''',
            '''                if self.dcu_runtime is not None:
                    self.dcu_runtime.close()
                    self.dcu_runtime = None''')
    return text


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.write_text(patch(path.read_text()))
