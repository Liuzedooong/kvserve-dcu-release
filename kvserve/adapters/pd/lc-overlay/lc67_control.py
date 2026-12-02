"""Owned HIP graphs and opt66-style coherent completion; no torch private ABI.

An encode call returns only after packet bytes and all actual lengths are ready.
The caller must still wait for Mooncake to consume the registered wire before
reusing it. A CPU completion marker does not replace GPU reader-buffer events.
"""
import ctypes as C


class LC67Control:
    def __init__(self, library, stream):
        self.library = library
        self.stream = stream
        self.handle = None
        self.counts = set()
        self.functions = {}
        p, i, u = C.c_void_p, C.c_int, C.c_uint
        signatures = {
            'lc67_control_create': ([], p),
            'lc67_capture_begin': ([p, p], i),
            'lc67_capture_end': ([p, p, p, i], i),
            'lc67_capture_abort': ([p, p], i),
            'lc67_encode_launch_wait': ([p, p, i, p, u], i),
            'lc67_restore_complete_wait': ([p, p, p, p, u], i),
            'lc67_control_destroy': ([p, p], i),
        }
        for name, (args, result) in signatures.items():
            function = getattr(library, name)
            function.argtypes, function.restype = args, result
            self.functions[name] = function
        self.handle = self.functions['lc67_control_create']()
        if not self.handle:
            raise RuntimeError('LC67 coherent host allocation failed; no silent fallback')
        self.lengths = (i * 32)()
        self.error = i()

    def _call(self, name, *args):
        if not self.handle:
            raise RuntimeError('LC67 controller is closed')
        code = self.functions[name](self.handle, self.stream.cuda_stream, *args)
        if code:
            raise RuntimeError((name, code))

    def capture(self, count, used_pointer, launch):
        if count in self.counts:
            return
        # Warmup and capture remain explicit startup/first-shape costs.
        launch()
        self.stream.synchronize()
        self._call('lc67_capture_begin')
        try:
            launch()
            self._call('lc67_capture_end', used_pointer, count)
        except BaseException:
            self.functions['lc67_capture_abort'](self.handle, self.stream.cuda_stream)
            raise
        self.counts.add(count)

    def encode(self, count):
        self._call('lc67_encode_launch_wait', count, self.lengths, 20000)
        return list(self.lengths[:count])

    def restore_complete(self, device_error_pointer):
        self._call('lc67_restore_complete_wait', device_error_pointer, C.byref(self.error), 20000)
        if self.error.value:
            raise RuntimeError(('LC67 frame validation/decode error', self.error.value))

    def close(self):
        if self.handle:
            self._call('lc67_control_destroy')
            self.handle = None
            self.counts.clear()
