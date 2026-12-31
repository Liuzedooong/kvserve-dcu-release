"""Evaluate a single HumanEval completion in a fresh, offline worker container."""

import json
import os
import re
import shutil
import subprocess
import uuid
from functools import lru_cache

from hook.kvs_wire import check

# The parent process inside the container controls the timeout and suppresses
# stdout/stderr. A clean exit alone (e.g. sys.exit(0)) is not a passing test.
WORKER = """
import json, secrets, subprocess, sys, tempfile
token = secrets.token_hex(32)
source = json.load(sys.stdin) + "\\nprint(" + repr(token) + ", flush=True)\\n"
try:
    with tempfile.TemporaryFile(dir="/tmp") as f:
        p = subprocess.run([sys.executable, "-I", "-B", "-S", "-"],
            input=source.encode(), stdout=f, stderr=subprocess.DEVNULL, timeout=5)
        f.seek(0, 2)
        f.seek(max(0, f.tell()-65))
        ok = p.returncode == 0 and f.read().strip() == token.encode()
except subprocess.TimeoutExpired:
    ok = False
print("PASS" if ok else "FAIL")
"""


def engine(runtime):
    return (
        [runtime, "--context", "default"]
        if runtime == "docker"
        else [runtime, "--remote=false"]
    )


@lru_cache(maxsize=1)
def sandbox():
    runtime = os.getenv("STEP5_RUNTIME") or (
        "podman" if shutil.which("podman") else "docker"
    )
    check(
        runtime in ("docker", "podman") and shutil.which(runtime),
        "HumanEval requires local Podman or Docker. See README.md",
    )
    check(
        not any(
            os.getenv(k)
            for k in (
                "DOCKER_HOST",
                "CONTAINER_HOST",
                "DOCKER_CONTEXT",
                "CONTAINER_CONNECTION",
            )
        ),
        "HumanEval requires a local container engine without remote overrides",
    )
    image = os.getenv("STEP5_PYTHON_IMAGE", "python:3.12-slim")
    check(image and not image.startswith("-"), "invalid local Python image")
    info = subprocess.run(
        engine(runtime) + ["image", "inspect", image],
        text=True,
        capture_output=True,
        timeout=20,
    )
    meta = json.loads(info.stdout)[0] if info.returncode == 0 else {}
    digest = meta.get("Id") or meta.get("ID") or ""
    check(
        info.returncode == 0 and re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", digest),
        f"cannot inspect {image} locally with {runtime}. Preload the image and check permissions",
    )
    return dict(runtime=runtime, image=digest)


def run_program(source):
    cfg = sandbox()
    name = "step5-grade-" + uuid.uuid4().hex
    command = engine(cfg["runtime"]) + [
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=32",
        "--memory=256m",
        "--cpus=1",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
        "--entrypoint=python3",
        cfg["image"],
        "-I",
        "-B",
        "-S",
        "-c",
        WORKER,
    ]
    try:
        result = subprocess.run(
            command,
            input=json.dumps(source),
            text=True,
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        subprocess.run(
            engine(cfg["runtime"]) + ["rm", "-f", name], capture_output=True, timeout=15
        )
        raise
    value = result.stdout.strip()
    check(
        result.returncode == 0 and value in ("PASS", "FAIL"),
        f"HumanEval sandbox failed ({result.returncode}): {result.stderr[-600:]}",
    )
    return float(value == "PASS")


def probe():
    check(
        run_program("assert 2 + 2 == 4") == 1.0 and run_program("assert False") == 0.0,
        "broken HumanEval sandbox",
    )
    return sandbox()


def program(row, text):
    # Accept full definitions (including imports) or a function body.
    import textwrap

    block = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, re.I | re.S)
    code = textwrap.dedent((block.group(1) if block else text).strip("\r\n"))
    name = row["entry_point"]
    if not re.search(r"^def\s+" + re.escape(name) + r"\s*\(", code, re.M):
        code = row["prompt"].rstrip() + "\n" + textwrap.indent(code, "    ")
    else:
        imports = "\n".join(
            line
            for line in row["prompt"].splitlines()
            if line.startswith(("from ", "import "))
        )
        code = imports + "\n" + code
    return code + "\n\n" + row["test"] + "\n\ncheck(" + name + ")\n"
