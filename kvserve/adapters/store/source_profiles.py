"""Startup-fixed KVServe compression profiles, independent of Mooncake I/O.

This is a small extensibility example, not an online controller. Each profile
binds one quantizer and one wire codec; no unknown backend is silently selected.
"""
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class CompressionProfile:
    name: str
    transformer: str
    quantizer: str
    codec: str
    bits: int
    group_size: int = 128

    @property
    def format(self):
        return f"dcu-{self.name}-v1"

    def payload_bytes(self, raw_bytes):
        if raw_bytes <= 0 or raw_bytes % (self.group_size * 2):
            raise ValueError("Unsupported KV page size for compression profile")
        packed_codes = raw_bytes * self.bits // 16
        metadata = raw_bytes * 4 // (2 * self.group_size)
        if self.codec == "bitpack4":
            # Original P1 format has a 16-byte fixed-width framing header.
            # MixHQ stores one BF16 minimum and scale per token row of 1024 BF16s.
            return packed_codes + metadata + 16
        return packed_codes + metadata


_PROFILES = {
    "int4-g128": CompressionProfile(
        "int4-g128", "identity", "symmetric-int4", "nibblepack", 4
    ),
    "int8-g128": CompressionProfile(
        "int8-g128", "identity", "symmetric-int8", "bytepack", 8
    ),
    "mixhq4-bitpack4": CompressionProfile(
        "mixhq4-bitpack4", "identity", "mixhq", "bitpack4", 4, 1024
    ),
    "hadamard-mixhq4-bitpack4": CompressionProfile(
        "hadamard-mixhq4-bitpack4", "hadamard", "mixhq", "bitpack4", 4, 1024
    ),
}


def available_profiles():
    return tuple(_PROFILES)


def resolve_profile(profile="int4-g128"):
    """Validate a profile name or a fixed modular-operator configuration."""
    if isinstance(profile, CompressionProfile):
        if _PROFILES.get(profile.name) != profile:
            raise ValueError("Unknown or modified KVServe profile")
        return profile
    if isinstance(profile, str):
        try:
            return _PROFILES[profile]
        except KeyError as exc:
            raise ValueError(f"Unknown KVServe profile {profile!r}") from exc
    if not isinstance(profile, Mapping):
        raise TypeError("KVServe compression profile must be a name or mapping")
    if set(profile) - {"transformer", "quantizer", "codec", "group_size", "name",
                       "pipeline", "transformer_config", "quantizer_config", "codec_config"}:
        raise ValueError("Unsupported KVServe profile field")
    if "pipeline" in profile and profile["pipeline"] != ["transformer", "quantizer", "codec"]:
        raise ValueError("Unsupported KVServe pipeline stage order")
    if profile.get("transformer_config", {}) not in ({}, None):
        raise ValueError("Transformer options are not enabled in this DCU example")
    if profile.get("codec_config", {}) not in ({}, None):
        raise ValueError("BitPack codec options are fixed by the wire protocol")
    q_cfg = profile.get("quantizer_config", {})
    if not isinstance(q_cfg, dict):
        raise TypeError("KVServe quantizer_config must be a mapping")
    if q_cfg and q_cfg != {"axis": "token", "num_levels": 15}:
        raise ValueError("MixHQ profile requires token axis and 15 levels for 4-bit codes")
    name = profile.get("name")
    if name is not None:
        chosen = resolve_profile(name)
    else:
        matches = [candidate for candidate in _PROFILES.values()
                   if candidate.transformer == profile.get("transformer", "identity")
                   and candidate.quantizer == profile.get("quantizer")
                   and candidate.codec == profile.get("codec")
                   and candidate.group_size == profile.get("group_size", 1024 if candidate.quantizer == "mixhq" else 128)]
        if len(matches) != 1:
            raise ValueError("Unsupported KVServe operator combination")
        chosen = matches[0]
    if any(profile.get(field, getattr(chosen, field)) != getattr(chosen, field)
           for field in ("transformer", "quantizer", "codec", "group_size")):
        raise ValueError("KVServe profile name and operator stages disagree")
    return chosen


def create_paged_runtime(profile, tensors, wire, stream, batch_size, **kwargs):
    """Instantiate an operator backend; connectors and Store own the I/O."""
    resolved = resolve_profile(profile)
    if resolved.name == "int4-g128":
        from . import PagedRuntime
        runtime = PagedRuntime(tensors, wire, stream, batch_size, **kwargs)
    elif resolved.name == "int8-g128":
        from .int8_runtime import Int8PagedRuntime
        runtime = Int8PagedRuntime(tensors, wire, stream, batch_size, **kwargs)
    elif resolved.quantizer == "mixhq" and resolved.codec == "bitpack4":
        from .mixhq_pipeline import ComposablePagedRuntime
        runtime = ComposablePagedRuntime(
            tensors, wire, stream, batch_size, profile=resolved, **kwargs
        )
    else:
        raise ValueError("No runtime registered for KVServe profile")
    runtime.profile = resolved
    runtime.format = resolved.format
    return runtime
