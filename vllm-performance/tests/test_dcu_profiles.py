"""Portable operator selection and GPU paged INT8 integration checks."""
import pytest

from kvserve_v1.compression.runtime.dcu.profiles import (
    available_profiles,
    resolve_profile,
)


def test_fixed_operator_config_and_wire_sizes():
    assert set(available_profiles()) == {
        "int4-g128", "int8-g128", "mixhq4-bitpack4",
        "hadamard-mixhq4-bitpack4",
    }
    for bits, codec in ((4, "nibblepack"), (8, "bytepack")):
        profile = resolve_profile({"transformer": "identity",
                                   "quantizer": f"symmetric-int{bits}",
                                   "codec": codec, "group_size": 128})
        assert profile.bits == bits
        raw = 36 * 256 * 1024
        assert profile.payload_bytes(raw) == raw * bits // 16 + raw // 64
    with pytest.raises(ValueError):
        resolve_profile({"transformer": "hadamard", "quantizer": "symmetric-int8",
                         "codec": "bytepack"})
    with pytest.raises(ValueError):
        resolve_profile({"name": "int8-g128", "codec": "nibblepack"})
    with pytest.raises(ValueError):
        resolve_profile("unknown")
    composed = resolve_profile({
        "pipeline": ["transformer", "quantizer", "codec"],
        "transformer": "hadamard", "quantizer": "mixhq", "codec": "bitpack4",
        "group_size": 1024,
        "quantizer_config": {"axis": "token", "num_levels": 15},
    })
    assert composed.name == "hadamard-mixhq4-bitpack4"
    assert composed.payload_bytes(36 * 256 * 1024) == (
        16 + 36 * 256 * 1024 // 4 + 36 * 256 * 1024 // 512
    )
    assert resolve_profile({"transformer": "identity", "quantizer": "mixhq",
                            "codec": "bitpack4"}).name == "mixhq4-bitpack4"
    with pytest.raises(ValueError, match="15 levels"):
        resolve_profile({"transformer": "hadamard", "quantizer": "mixhq",
                         "codec": "bitpack4", "quantizer_config":
                         {"axis": "token", "num_levels": 16}})
    with pytest.raises(ValueError, match="combination"):
        resolve_profile({"transformer": "hadamard", "quantizer": "symmetric-int8",
                         "codec": "bitpack4"})


@pytest.mark.parametrize("mode", ["int8-g128"])
def test_int8_gpu_page_roundtrip(mode):
    import torch
    from kvserve_v1.compression.runtime.dcu import create_paged_runtime
    if not torch.cuda.is_available():
        pytest.skip("requires DCU/CUDA")
    torch.manual_seed(321)
    src = [torch.randn(4, 2, 64, 8, 128, dtype=torch.bfloat16, device="cuda")
           for _ in range(36)]
    dst = [torch.full_like(page, -9) for page in src]
    raw = 36 * 256 * 1024
    profile = resolve_profile(mode)
    payload = profile.payload_bytes(raw)
    src_wire = torch.empty((8, raw), dtype=torch.uint8, device="cuda")
    dst_wire = torch.empty((8, payload), dtype=torch.uint8, device="cuda")
    sender = create_paged_runtime(profile, src, src_wire, torch.cuda.Stream(), 8)
    receiver = create_paged_runtime(profile, dst, dst_wire, torch.cuda.Stream(), 8,
                                    encode=False)
    try:
        result = sender.encode([1, 3])
        result.event.synchronize()
        for i in range(2):
            dst_wire[i].copy_(src_wire[i, :payload])
        torch.cuda.synchronize()
        receiver.decode([(0, 2), (1, 0)]).synchronize()
        for expected, actual in zip(src, dst):
            for start, end in ((1, 2), (3, 0)):
                e = expected[start].float()
                a = actual[end].float()
                relative = ((e - a) ** 2).mean() / (e ** 2).mean()
                assert relative.item() < 0.003
            assert (actual[1] == -9).all()
            assert (actual[3] == -9).all()
        assert sender.block_id(sender.vectors[3], sender.lengths) == 3
        with pytest.raises(ValueError):
            sender.block_id(sender.vectors[1][:-1], sender.lengths)
    finally:
        sender.close()
        receiver.close()


@pytest.mark.parametrize("profile_name", ["mixhq4-bitpack4", "hadamard-mixhq4-bitpack4"])
@pytest.mark.parametrize("layout", [(2, 64, 8, 128), (2, 8, 64, 128), "hcu-strided-lbnhc"])
def test_composed_gpu_operator_roundtrip(profile_name, layout):
    """Actual P0 Hadamard/MixHQ and P1 BitPack/Unpack, not PyTorch emulation."""
    import torch
    from kvserve_v1.compression.runtime.dcu import create_paged_runtime
    if not torch.cuda.is_available():
        pytest.skip("requires HCU/DCU GPU")
    torch.manual_seed(7701)
    if layout == "hcu-strided-lbnhc":
        source = [torch.randn(3, 2, 8, 64, 128, dtype=torch.bfloat16,
                              device="cuda").permute(0, 1, 3, 2, 4)
                  for _ in range(36)]
        assert source[0].stride() == (131072, 65536, 128, 8192, 1)
    else:
        source = [torch.randn((3, *layout), dtype=torch.bfloat16, device="cuda")
                  for _ in range(36)]
    target = [torch.full_like(layer, -27, memory_format=torch.preserve_format)
              for layer in source]
    profile = resolve_profile(profile_name)
    payload = profile.payload_bytes(36 * 256 * 1024)
    sender_wire = torch.zeros((8, 36 * 256 * 1024), device="cuda", dtype=torch.uint8)
    receiver_wire = torch.zeros((8, payload), device="cuda", dtype=torch.uint8)
    sender = create_paged_runtime(profile, source, sender_wire, torch.cuda.Stream(), 8)
    receiver = create_paged_runtime(profile, target, receiver_wire, torch.cuda.Stream(), 8,
                                    encode=False)
    try:
        encoded = sender.encode([1])
        encoded.event.synchronize()
        assert encoded.page_bytes == payload
        receiver_wire[0].copy_(sender_wire[0, :payload])
        torch.cuda.synchronize()
        assert bytes(receiver_wire[0, :5].cpu().tolist()) == b"KBP\x01\x04"
        receiver.decode([(0, 2)]).synchronize()
        errors = []
        for original, restored in zip(source, target):
            assert (restored[0] == -27).all()
            assert (restored[1] == -27).all()
            expected, observed = original[1].float(), restored[2].float()
            relative = ((expected-observed)**2).mean() / (expected**2).mean()
            errors.append(relative.item())
            assert torch.isfinite(observed).all()
        assert max(errors) < 0.15, f"large reconstruction error: {max(errors)}"
        assert sender.block_id(sender.vectors[1], sender.lengths) == 1
        with pytest.raises(ValueError):
            sender.block_id(sender.vectors[1][:-1], sender.lengths)
    finally:
        sender.close()
        receiver.close()
