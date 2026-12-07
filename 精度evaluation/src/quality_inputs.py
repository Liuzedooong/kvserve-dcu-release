"""Check locked evaluation inputs without importing the inference engine."""

from hashlib import sha256
import json
from pathlib import Path
import re


MODEL_FILES = {
    "config.json": "2a0c2566281a3e6960ec0c75bd47af22fe064301b5628a03f975a779e91c17d5",
    "model.safetensors.index.json": "53fd0a37e212c1e23953bf82d8722d99c7ea54a14f8f7893a2ff200a1f65978f",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
}

UNIFORM = {"name": "uniform-kv-4bit", "transform": "none", "k_bits": 4, "v_bits": 4,
           "k_axis": "channel", "v_axis": "token", "gdn": "int4_affine_g64"}
MIXHQ = {**UNIFORM, "name": "mixhq-kv-4bit-2bit", "low_bits": 2, "low_quantizer": "ternary",
         "high_permille": 400, "low_rms_threshold": 2.10, "fill": "recency",
         "fallback": "uniform-kv-4bit"}


def token_fingerprint(tokens):
    return sha256(json.dumps(list(tokens)).encode()).hexdigest()


def load(config_path, prepared_path, prompt_root):
    config = json.loads(config_path.read_text())
    expected = {"gpqa-diamond": ("choice", UNIFORM), "aime": ("integer", UNIFORM),
                "openmrcr": ("mrcr", MIXHQ)}[config["dataset"]]
    if (config["scorer"], config["preset"]) != expected:
        raise ValueError(f"Cannot change the fixed evaluation preset for {config['dataset']}")
    content = prepared_path.read_bytes()
    if sha256(content).hexdigest() != config["prepared_sha256"]:
        raise ValueError(f"Frozen prepared.json fingerprint differs for {config['dataset']}")
    rows = [row for row in json.loads(content) if row["split"] == "eval"]
    ids = {row["sample_id"] for row in rows}
    if len(ids) != len(rows) or len(rows) != config["questions"]:
        raise ValueError("Frozen cohort size or uniqueness check failed")
    for row in rows:
        sid, tokens = row["sample_id"], row["tokens"]
        if (not re.fullmatch(r"[a-z0-9-]+", sid) or not tokens
                or len(tokens) + config["max_output_tokens"] > config["context_tokens"]
                or token_fingerprint(tokens) != row["token_sha256"]):
            raise ValueError(f"Invalid prompt identity or token budget for {sid}")
        if config["scorer"] == "mrcr":
            if row["prompt_file"] != f"prompts/{sid}.json" or row["needles"] not in (2, 4, 8):
                raise ValueError(f"Invalid OpenMRCR prompt record for {sid}")
            prompt = prompt_root / row["prompt_file"]
            if sha256(prompt.read_bytes()).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"OpenMRCR input message fingerprint differs for {sid}")
    return config, rows


def check_model(model):
    for relative, expected in MODEL_FILES.items():
        path = model / relative
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Model or tokenizer fingerprint differs at {path}")


if __name__ == "__main__":
    import sys

    config, rows = load(*(Path(path) for path in sys.argv[1:4]))
    if len(sys.argv) == 5:
        check_model(Path(sys.argv[4]))
    print(f"{config['dataset']}: {len(rows)} frozen evaluation inputs verified")
