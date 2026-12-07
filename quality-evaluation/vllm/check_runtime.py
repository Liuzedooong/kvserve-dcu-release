"""Verify the exact HYGON vLLM runtime sources expected by the cache adapter."""

from hashlib import sha256
import json
from pathlib import Path


def check_runtime(root, release):
    for relative, expected in release["source_hashes"].items():
        path = root / relative
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"HYGON vLLM runtime fingerprint differs at {path}")


if __name__ == "__main__":
    import sys

    release = json.loads(Path(__file__).with_name("release.json").read_text())
    check_runtime(Path(sys.argv[1]), release)
    print(f"Verified {release['version']} source fingerprints")
