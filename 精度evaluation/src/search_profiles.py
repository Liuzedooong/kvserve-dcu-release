"""Search space and shortlist policy, usable before loading the runtime."""
from dataclasses import dataclass
from itertools import product
import random
import re
from decimal import Decimal, InvalidOperation


AXES = ("channel", "token", "tensor")
MIXED = re.compile(r"r([0-9]{1,4})-k([0-9]+)-([0-9]+)-v([0-9]+)-([0-9]+)-(channel|token|tensor)-(channel|token|tensor)")


def attention_profile(spec):
    if isinstance(spec, str):
        attention_settings(spec)
        return spec
    expected = {"low_head_ratio", "key_axis", "value_axis"}
    precision = {"key_levels", "value_levels", "key_bits", "value_bits"}
    if not isinstance(spec, dict) or spec.keys() - expected - precision or not expected <= spec.keys():
        raise ValueError("Attention profiles require low_head_ratio, key_axis, value_axis, and K/V precision")
    try:
        fraction = Decimal(str(spec["low_head_ratio"])) * 1000
    except InvalidOperation as exc:
        raise ValueError("Invalid low_head_ratio") from exc
    if not fraction.is_finite() or not 0 <= fraction <= 1000 or fraction != int(fraction):
        raise ValueError("low_head_ratio must be between 0 and 1 with at most three decimals")

    def pair(part):
        fields = [key for key in (part + "_levels", part + "_bits") if key in spec]
        if len(fields) != 1:
            raise ValueError(f"Specify either {part}_levels or {part}_bits as [high, low]")
        field = fields[0]
        values = spec[field]
        if not isinstance(values, list) or len(values) != 2 or any(type(n) is not int for n in values):
            raise ValueError(f"{field} must be an integer [high, low] pair")
        if field.endswith("_bits"):
            if not all(1 <= n <= 5 for n in values):
                raise ValueError(f"{field} supports 1–5 bits")
            values = [1 << n for n in values]
        return values

    kh, kl = pair("key")
    vh, vl = pair("value")
    name = (f"r{int(fraction)}-k{kh}-{kl}-v{vh}-{vl}-"
            f"{spec['key_axis']}-{spec['value_axis']}")
    attention_settings(name)
    return name


def attention_settings(name):
    if name == "uniform16":
        return 0, 16, 16, 16, 16, "channel", "token"
    if name == "mixed16_8":
        return 500, 16, 8, 16, 8, "channel", "token"
    match = MIXED.fullmatch(name)
    if not match:
        raise ValueError(f"Unknown attention profile {name!r}")
    fraction, kh, kl, vh, vl = map(int, match.groups()[:5])
    if not (0 <= fraction <= 1000 and 2 <= kl <= kh <= 32 and 2 <= vl <= vh <= 32):
        raise ValueError(f"Invalid ratio or quantization levels in {name}")
    return fraction, kh, kl, vh, vl, *match.groups()[5:]


@dataclass(frozen=True)
class Candidate:
    transform: str
    attention: str
    linear: str

    def __post_init__(self):
        if (self.transform not in ("hadamard", "none") or
                self.linear not in ("int4_affine_g64", "int4_affine_g128", "int4_symmetric_g128")):
            raise ValueError(f"Unsupported search candidate {self}")
        attention_settings(self.attention)

    @property
    def name(self):
        return "__".join((self.transform, self.attention, self.linear))



def validate_config(config):
    fields = {"prompt_style", "max_output_tokens", "transforms", "attention_levels",
              "linear_quantizers", "replay_budget", "shortlist", "linear_control",
              "search_preference", "screen_size", "seed", "snapshot_bytes_per_question",
               "native_batch_size", "replay_batch_size",
              "seconds_per_generated_token", "model_startup_seconds", "allow_mechanism_only",
              "max_model_len"}
    for field, maximum in (("native_batch_size", 64), ("replay_batch_size", 16)):
        count = config.get(field, 1)
        if type(count) is not int or not 1 <= count <= maximum:
            raise ValueError(f"{field} must be in [1, {maximum}]")
    if unknown := config.keys() - fields:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}")
    if config.get("prompt_style", "reasoning") not in ("reasoning", "answer_only"):
        raise ValueError("Unsupported AIME prompt style")
    context = config.get("max_model_len", 4096)
    if type(context) is not int or not 4096 <= context <= 262144:
        raise ValueError("Model context must be within 4096–262144")
    if type(config["max_output_tokens"]) is not int or not 2 <= config["max_output_tokens"] < context:
        raise ValueError("The output limit must allow a decode step and fit the model context")
    if (not set(config["transforms"]) <= {"none", "hadamard"} or
            type(config["replay_budget"]) is not int or not 1 <= config["replay_budget"] <= 16):
        raise ValueError("Unsupported transform or replay budget (1–16)")
    axes = [config[key] for key in ("transforms", "attention_levels", "linear_quantizers")]
    if any(not values or len(values) != len(set(values)) for values in axes):
        raise ValueError("Provide nonempty, unique search axes")
    if len(axes[0]) * len(axes[1]) * len(axes[2]) > 1024:
        raise ValueError("Choose at most 1024 candidate combinations per run")
    for fields in product(*axes):
        Candidate(*fields)
    slots = config.get("shortlist")
    if slots is not None and (set(slots) != {"quality", "size", "explore"} or
                              any(type(n) is not int or n < 0 for n in slots.values()) or
                              sum(slots.values()) != config["replay_budget"]):
        raise ValueError("Shortlist needs quality/size/explore slots summing to replay_budget")
    paired = config.get("linear_control")
    if paired and (paired not in config["linear_quantizers"] or config["replay_budget"] < 3):
        raise ValueError("The paired GDN control requires an allowed quantizer and an extra replay slot")



def shortlist(candidates, metrics, config):
    budget = config["replay_budget"]
    slots = config.get("shortlist") or {"quality": (budget + 1) // 2,
                                        "size": int(budget >= 2), "explore": max(0, budget // 2 - 1)}
    vectors = {c: metrics(c) for c in candidates}

    def clearly_dominates(left, right):
        if any(a > b for a, b in zip(left, right)):
            return False
        byte_gain = left[0] <= right[0] * .97
        error_gain = any(b - a >= .01 for a, b in zip(left[1:], right[1:]))
        return byte_gain or error_gain

    survivors = [c for c in candidates if not any(
        other.transform == c.transform and clearly_dominates(vectors[other], vectors[c])
        for other in candidates if other != c)]
    choice, reason = [], {}

    def add(candidate, why):
        choice.append(candidate)
        reason[candidate.name] = why

    for slot in range(slots["quality"]):
        remaining = [c for c in survivors if c not in choice]
        if not remaining:
            break
        unseen = [c for c in remaining if c.transform not in {p.transform for p in choice}]
        axis = 1 + slot % 4
        add(min(unseen or remaining, key=lambda c: (vectors[c][axis], max(vectors[c][1:]),
                                                   vectors[c][0], c.name)),
            ("low_k_error", "low_v_error", "low_gdn_ssm_error", "low_gdn_conv_error")[axis - 1])
    paired = config.get("linear_control")
    if paired and choice:
        primary = choice[0]
        control = Candidate(primary.transform, primary.attention, paired)
        if control not in choice:
            add(control, "paired_gdn_control")
    for _ in range(slots["size"]):
        remaining = [c for c in survivors if c not in choice]
        if len(choice) >= budget or not remaining:
            break
        add(min(remaining, key=lambda c: (vectors[c][0], max(vectors[c][1:]), c.name)),
            "high_compression_proxy")
    explore = random.Random(config.get("seed", 20261118))
    pool = sorted((c for c in survivors if c not in choice), key=lambda c: c.name)
    explore.shuffle(pool)
    for candidate in pool[:min(slots["explore"], max(0, budget - len(choice)))]:
        add(candidate, "exploration")
    return choice, reason, [c.name for c in candidates if c not in survivors]
