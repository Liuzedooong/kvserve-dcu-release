"""Gather/scatter registered device byte ranges, on the current GPU stream."""
import triton
import triton.language as tl


@triton.jit
def _copy_segments(ptrs, sizes, offsets, contiguous, BLOCK: tl.constexpr,
                   SCATTER: tl.constexpr):
    segment = tl.program_id(1)
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    address = tl.load(ptrs + segment)
    length = tl.load(sizes + segment)
    offset = tl.load(offsets + segment)
    remote = address.to(tl.pointer_type(tl.uint8)) + index
    local = contiguous + offset + index
    if SCATTER:
        data = tl.load(local, mask=index < length, other=0)
        tl.store(remote, data, mask=index < length)
    else:
        data = tl.load(remote, mask=index < length, other=0)
        tl.store(local, data, mask=index < length)


def copy_segments(descriptors, contiguous, count, max_segment, *, scatter):
    if count <= 0 or max_segment <= 0:
        raise ValueError("empty descriptor vector")
    _copy_segments[(triton.cdiv(max_segment, 1024), count)](
        descriptors[0], descriptors[1], descriptors[2], contiguous,
        BLOCK=1024, SCATTER=scatter, num_warps=4)
