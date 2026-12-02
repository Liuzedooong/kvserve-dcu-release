"""Build optional, independently validated P0/P1 HIP operators for gfx936.

Run in the same HCU PyTorch 2.11 / DTK environment as vLLM 0.28.1. The output
is an untracked machine-specific artifact, not a portable source dependency.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def build(source: Path, output: Path) -> None:
    import torch
    from torch.utils.cpp_extension import load_inline

    if torch.version.hip is None:
        raise RuntimeError("DCU native operator build requires PyTorch HIP")
    output.mkdir(parents=True, exist_ok=True)
    build_dir = output / "build_p0"
    build_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "2")
    ops = source / "p0_hip"
    module = load_inline(
        name="kvserve_dcu_p0_hip_ops",
        cpp_sources=(ops / "bindings.cpp").read_text(),
        cuda_sources=[(ops / name).read_text()
                      for name in ("block_io.cu", "hadamard.cu", "mixhq.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "--offload-arch=gfx936"],
        build_directory=str(build_dir),
        verbose=True,
    )
    copy_to = output / Path(module.__file__).name
    shutil.copy2(module.__file__, copy_to)
    print("P0 compiled:", copy_to, flush=True)

    hipcc = shutil.which("hipcc")
    if not hipcc:
        raise RuntimeError("Cannot find hipcc in the DCU runtime image")
    p1 = output / "libkvserve_dcu_p1_bitpack4.so"
    subprocess.run([
        hipcc, "-O3", "-shared", "-fPIC", "--offload-arch=gfx936",
        str(source / "p1/bitpack/bitpack4.hip"),
        str(source / "p1/bitunpack/p1_decode.hip"),
        "-o", str(p1),
    ], check=True)
    print("P1 compiled:", p1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    build(Path(__file__).resolve().parent, Path(args.out).resolve())
