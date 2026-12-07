"""Explicit operator specifications and read-compatible historical method IDs."""
from dataclasses import dataclass
from itertools import product

TRANSFORMS = ("none", "hadamard")
QUANTIZERS = ("raw", "fp8_e4m3_g128", "fp4_e2m1_g32", "int4_affine_g64",
              "mixhq_affine16", "mixhq_component16_8")
CODECS = ("none", "zstd1", "zstd3")
ATTENTION_AXES = ("channel_token", "token_channel", "channel_channel", "token_token")
LINEAR_AXES = ("last", "tensor")
LEGACY_QUANT = {"fp8": QUANTIZERS[1], "fp4": QUANTIZERS[2], "int4": QUANTIZERS[3],
                "kvserve": QUANTIZERS[4]}


@dataclass(frozen=True)
class Profile:
    transform: str
    attention: str
    linear: str
    codec: str
    kv_axis: str = "channel_token"
    state_axis: str = "last"

    def __post_init__(self):
        for value, choices in zip(self.fields,
                                  (TRANSFORMS, QUANTIZERS, QUANTIZERS, CODECS,
                                   ATTENTION_AXES, LINEAR_AXES)):
            if value not in choices:
                raise ValueError(f"Unsupported operator {value!r}, choose from {choices}")
        if self.attention == self.linear == "raw" and self.transform != "none":
            raise ValueError("The raw control has no transform")
        if not self.attention.startswith("mixhq_") and self.kv_axis != "channel_token":
            raise ValueError("Alternate K/V axes require affine attention quantization")
        if not self.linear.startswith("mixhq_") and self.state_axis != "last":
            raise ValueError("Alternate state axes require affine linear quantization")

    @property
    def fields(self):
        return (self.transform, self.attention, self.linear, self.codec, self.kv_axis, self.state_axis)

    @property
    def method(self):
        return "tune1__" + "__".join(self.fields)

    @property
    def quality_key(self):
        # Changing the lossless wrapper leaves the restored tensors invariant.
        return self.fields[:3] + self.fields[4:]


def same(quantizer, transform="none", codec="none"):
    return Profile(transform, quantizer, quantizer, codec)


LEGACY = {
    "identity_zstd": same("raw", codec="zstd3"),
    **{name: same(name) for name in QUANTIZERS[1:4]},
    **{f"rht_{name}_zstd": same(name, "hadamard", "zstd3") for name in QUANTIZERS[1:4]},
    "kvserve_rht_16_zstd": same("mixhq_affine16", "hadamard", "zstd3"),
    "kvserve_rht_mixed16_8_zstd": same("mixhq_component16_8", "hadamard", "zstd3"),
    "fp4_attention_fp8_linear_zstd": Profile("none", QUANTIZERS[2], QUANTIZERS[1], "zstd3"),
}
for transform, attention, linear in product(TRANSFORMS, LEGACY_QUANT, LEGACY_QUANT):
    prefix = "rht_" if transform == "hadamard" else ""
    method = f"{prefix}attention_{attention}_linear_{linear}_zstd"
    LEGACY[method] = Profile(transform, LEGACY_QUANT[attention], LEGACY_QUANT[linear], "zstd3")

# Preserve the originally vetted default experiment. Search uses the stage pools.
METHODS = ["identity_zstd", *QUANTIZERS[1:4], "rht_fp4_e2m1_g32_zstd",
           "kvserve_rht_16_zstd", "kvserve_rht_mixed16_8_zstd", "fp4_attention_fp8_linear_zstd"]


def resolve(method):
    if method in LEGACY:
        return LEGACY[method]
    namespace, *fields = method.split("__")
    if namespace != "tune1" or len(fields) != 6:
        raise ValueError(f"Unknown compression method {method!r}")
    return Profile(*fields)


def enumerate_profiles(pool):
    required = {"transform", "attention", "linear", "codec"}
    if not required <= pool.keys() or pool.keys() - required - {"kv_axis", "state_axis"}:
        raise ValueError("Specify transform, attention, linear and codec pools; axes are optional")
    choices = (TRANSFORMS, QUANTIZERS, QUANTIZERS, CODECS, ATTENTION_AXES, LINEAR_AXES)
    values = [pool.get(field, [allowed[0]]) for field, allowed in
              zip(("transform", "attention", "linear", "codec", "kv_axis", "state_axis"), choices)]
    for axis, allowed in zip(values, choices):
        if not isinstance(axis, list) or not axis or set(axis) - set(allowed):
            raise ValueError(f"Expected a nonempty list of operators from {allowed}")
    profiles = set()
    for transform, attention, linear, codec, kv_axis, state_axis in product(*values):
        if attention == linear == "raw" and transform != "none":
            continue
        profiles.add(Profile(transform, attention, linear, codec,
                             kv_axis if attention.startswith("mixhq_") else "channel_token",
                             state_axis if linear.startswith("mixhq_") else "last"))
    if not profiles:
        raise ValueError("The stage pool has no valid combination")
    return sorted(profiles, key=lambda profile: profile.fields)
