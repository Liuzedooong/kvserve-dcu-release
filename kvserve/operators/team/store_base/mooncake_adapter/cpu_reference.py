"""Independent CPU INT4 wire/decode verification from complete BF16 bytes."""
import math
import numpy as np


def _fp32_to_bf16_bits(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even; inputs are required finite.
    rounded = bits + np.uint32(0x7fff) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype("<u2")


def verify_int4(raw, payload, restored):
    """Compare all source BF16 bytes, all wire bytes, all decoded bytes.

    The encoding is 128 BF16 values -> 64 packed nibbles + one fp32 scale.
    Failures raise; output reports lossy reconstruction error, not task quality.
    """
    if len(raw) == 0 or len(raw) % 256 or len(restored) != len(raw):
        raise ValueError("invalid BF16 object lengths")
    elements = len(raw) // 2
    code_bytes, scale_bytes = elements // 2, elements // 128 * 4
    if len(payload) != code_bytes + scale_bytes:
        raise ValueError("invalid INT4 payload length")
    input_bits = np.frombuffer(raw, dtype="<u2")
    decoded_bits = np.frombuffer(restored, dtype="<u2")
    source = (input_bits.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(-1, 128)
    if not np.isfinite(source).all():
        raise ValueError("input contains nonfinite BF16 values")
    codes = np.frombuffer(payload[:code_bytes], dtype=np.uint8).reshape(-1, 64)
    scales = np.frombuffer(payload[code_bytes:], dtype="<f4")
    # Bound peak CPU memory while still comparing every group and byte.
    ref_bytes = bytearray(len(raw))
    squared_error = squared_source = 0.0
    max_abs = 0.0
    mismatched_values = mismatched_code_bytes = mismatched_scales = 0
    max_code_delta = 0
    max_scale_relative = 0.0
    bound_violations = 0
    for start in range(0, len(scales), 8192):
        end = min(start + 8192, len(scales))
        x = source[start:end]
        peak = np.max(np.abs(x), axis=1)
        scale = np.where(peak > 0, peak / np.float32(7.0), np.float32(1.0)).astype(np.float32)
        normalized = x / scale[:, None]
        reference_q = np.where(normalized < 0, -np.floor(-normalized + np.float32(.5)),
                               np.floor(normalized + np.float32(.5)))
        reference_q = np.clip(reference_q, -7, 7).astype(np.int16)
        packed = ((reference_q[:, 0::2] + 8) | ((reference_q[:, 1::2] + 8) << 4)).astype(np.uint8)
        actual_codes = codes[start:end]
        actual_scales = scales[start:end]
        if not np.isfinite(actual_scales).all() or np.any(actual_scales <= 0):
            raise ValueError("invalid GPU scale")
        if np.any((actual_codes & 15) == 0) or np.any((actual_codes >> 4) == 0):
            raise ValueError("invalid signed INT4 code")
        actual_q = np.empty_like(reference_q)
        actual_q[:, 0::2] = (actual_codes & 15).astype(np.int16) - 8
        actual_q[:, 1::2] = (actual_codes >> 4).astype(np.int16) - 8
        code_delta = np.abs(actual_q - reference_q)
        mismatched_values += int(np.count_nonzero(code_delta))
        mismatched_code_bytes += int(np.count_nonzero(packed != actual_codes))
        max_code_delta = max(max_code_delta, int(np.max(code_delta)))
        mismatched_scales += int(np.count_nonzero(scale.view(np.uint32) != actual_scales.view(np.uint32)))
        relative = np.abs(actual_scales.astype(np.float64)-scale.astype(np.float64)) / np.maximum(np.abs(scale.astype(np.float64)), 1e-300)
        max_scale_relative = max(max_scale_relative, float(np.max(relative)))
        # The independent CPU decoder consumes the *actual* Store payload.
        reconstructed = (actual_q.astype(np.float32) * actual_scales[:, None]).astype(np.float32)
        ref_bits = _fp32_to_bf16_bits(reconstructed).reshape(-1)
        lo, hi = start * 128, end * 128
        if not np.array_equal(ref_bits, decoded_bits[lo:hi]):
            raise ValueError("restored BF16 bytes differ from CPU decode reference")
        ref_bytes[lo*2:hi*2] = ref_bits.tobytes()
        actual = (ref_bits.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(-1, 128)
        diff = actual.astype(np.float64) - x.astype(np.float64)
        # 0.5 quantization step plus a conservative 0.05 step for BF16
        # rounding and finite-precision arithmetic near half-step ties.
        tolerance = .55 * actual_scales.astype(np.float64)[:, None] + np.finfo(np.float32).tiny
        bound_violations += int(np.count_nonzero(np.abs(diff) > tolerance))
        squared_error += float(np.sum(diff * diff))
        squared_source += float(np.sum(x.astype(np.float64) ** 2))
        max_abs = max(max_abs, float(np.max(np.abs(diff))))
    if max_code_delta > 1 or max_scale_relative > 1e-6 or bound_violations:
        raise ValueError("GPU quantization differs from CPU reference beyond the allowed error bound")
    return {"source_bytes": len(raw), "payload_bytes": len(payload),
            "restored_bytes": len(restored), "all_restored_bytes_match_cpu": True,
            "code_values_differing_from_cpu": mismatched_values,
            "code_value_mismatch_fraction": mismatched_values / elements,
            "code_bytes_differing_from_cpu": mismatched_code_bytes,
            "max_quant_level_difference": max_code_delta,
            "scale_groups_differing_from_cpu": mismatched_scales,
            "max_scale_relative_difference": max_scale_relative,
            "absolute_error_bound": "0.55 * actual group scale + float32 tiny",
            "error_bound_violations": bound_violations,
            "source_bit_equal_restored": raw == restored,
            "relative_l2_error": math.sqrt(squared_error / max(squared_source, 1e-300)),
            "max_abs_error": max_abs}, bytes(ref_bytes)


def verify_raw(raw, payload, restored):
    if not raw or raw != payload or raw != restored:
        raise ValueError("native Store raw payload or restored bytes differ")
    return {"source_bytes": len(raw), "payload_bytes": len(payload),
            "restored_bytes": len(restored), "all_raw_bytes_equal": True}, raw
