"""Copy compact batch payloads into selected GPU-resident L2 slots."""
import triton
import triton.language as tl


@triton.jit
def _scatter_payloads(source, destination, slot_ids, SLOT_BYTES: tl.constexpr,
                      BLOCK: tl.constexpr):
    slot = tl.program_id(1)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # A single compressed slot is about 2.39 MiB. Real L2 pools have more
    # than 856 slots, so the byte offset must be formed in 64-bit arithmetic.
    target = tl.load(slot_ids + slot).to(tl.int64)
    payload = tl.load(source + slot * SLOT_BYTES + offset,
                      mask=offset < SLOT_BYTES, other=0)
    tl.store(destination + target * SLOT_BYTES + offset, payload,
             mask=offset < SLOT_BYTES)


def scatter_payloads(source, destination, slot_ids, count, slot_bytes):
    if count <= 0 or slot_bytes <= 0:
        raise ValueError("empty L2 payload batch")
    _scatter_payloads[(triton.cdiv(slot_bytes, 1024), count)](
        source, destination, slot_ids, slot_bytes, BLOCK=1024, num_warps=4)


def commit_payloads(source, destination, slot_ids_gpu, slot_ids_host, slots, slot_bytes):
    """Commit in order when eviction reuses a destination within the batch.

    The caller makes the target GPU stream current and synchronizes before
    changing the pinned host index buffer or publishing the inserted keys.
    """
    if len(set(slots)) != len(slots):
        for index, slot in enumerate(slots):
            destination[slot].copy_(source[index], non_blocking=True)
        return True
    slot_ids_host.numpy()[:len(slots)] = slots
    slot_ids_gpu[:len(slots)].copy_(slot_ids_host[:len(slots)], non_blocking=True)
    scatter_payloads(source, destination, slot_ids_gpu, len(slots), slot_bytes)
    return False
