#!/usr/bin/env python3
"""Step5 local-to-node runner. No remote dispatch or global process cleanup."""

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
from pathlib import Path

from backend import Live, load, save
from data import METRICS, dataset_file, prepare, select, validate
from hook.kvs_wire import check
from search import Campaign, validate_policy
from space import candidates, initial, key, limits

ROOT = Path(__file__).resolve().parent


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def manifest(model, source, plugin, tasks):
    files = (
        list(ROOT.glob("*.py"))
        + list((ROOT / "hook").glob("*.py"))
        + [ROOT / "serve.sh", ROOT / "hook/mask.json"]
    )
    docs = {str(f.relative_to(ROOT)): sha(f) for f in files}
    for name in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    ]:
        if (model / name).is_file():
            docs["model/" + name] = sha(model / name)
    for k in tasks:
        f = dataset_file(source, k)
        h = hashlib.sha256()
        with f.open("rb") as stream:
            for part in iter(lambda: stream.read(1 << 20), b""):
                h.update(part)
        docs[k] = h.hexdigest()
    import importlib.metadata as md

    for lib in ["torch", "vllm", "transformers"]:
        docs[lib] = md.version(lib)
    docs["plugin"] = key(
        {str(p.relative_to(plugin)): sha(p) for p in sorted(plugin.rglob("*.py"))}
    )
    return docs


def preflight(args, out, policy):
    import torch
    from transformers import AutoTokenizer

    check(
        platform.system() == "Linux"
        and torch.version.hip
        and torch.cuda.device_count() == 8,
        "requires exactly 8 visible HIP devices",
    )
    check(shutil.which("vllm") and shutil.which("bash"), "missing vllm CLI or bash")
    check(
        0 < float(os.getenv("STEP5_MEMORY_UTILIZATION", "0.90")) < 1,
        "invalid memory utilization",
    )
    check(0 <= args.port <= 65485, "invalid service port")
    check(shutil.disk_usage(out).free >= 2 * 1024**3, "need 2 GiB free for run records")
    model = args.model.resolve(strict=True)
    spec = importlib.util.find_spec("vllm_hcu")
    check(
        (spec and spec.origin) or os.getenv("STEP5_PLUGIN"),
        "install vllm_hcu including compiled hcu_ops",
    )
    installed = (
        Path(spec.origin).parent
        if spec and spec.origin
        else Path(os.environ["STEP5_PLUGIN"]).resolve() / "vllm_hcu"
    )
    plugin = (
        Path(os.environ["STEP5_PLUGIN"]).resolve() / "vllm_hcu"
        if os.getenv("STEP5_PLUGIN")
        else installed
    )
    check(
        (plugin / "v1/step5_execution.py").is_file(), "plugin lacks v1.step5_execution"
    )
    check(
        any(installed.glob("hcu_ops*.so")) or any(plugin.glob("hcu_ops*.so")),
        "missing HCU extension",
    )
    cfg = load(model / "config.json")
    c = cfg.get("text_config", cfg)
    check(
        (c["num_hidden_layers"], c["head_dim"], c["sliding_window"]) == (92, 192, 512),
        "unsupported Step5 layout",
    )
    check(
        c["layer_types"]
        == ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(92)],
        "layer order mismatch",
    )
    idx = model / "model.safetensors.index.json"
    shards = (
        sorted(set(load(idx)["weight_map"].values()))
        if idx.exists()
        else [p.name for p in model.glob("*.safetensors")]
    )
    check(
        shards
        and all(
            (model / s).is_file() and (model / s).stat().st_size > 0 for s in shards
        ),
        "missing model shard",
    )
    check(
        args.dev >= 4 and args.per_task >= 12 and args.model_id.strip(),
        "need >=4 dev and >=12 held-out rows per task, and immutable model ID",
    )
    tasks = list(policy["max_new_tokens"])
    docs = manifest(model, args.data, plugin, tasks)
    if "humaneval" in tasks:
        import code_eval

        docs["sandbox"] = code_eval.probe()
    docs["hcu_extensions"] = {
        p.name: sha(p)
        for base in (plugin, installed)
        for p in sorted(base.glob("hcu_ops*.so"))
    }
    docs["hip_version"] = torch.version.hip
    docs["python"] = platform.python_version()
    docs["memory_utilization"] = os.environ.get("STEP5_MEMORY_UTILIZATION", "0.90")
    docs["weights_inventory"] = key(
        [
            (s, (model / s).stat().st_size, (model / s).stat().st_mtime_ns)
            for s in shards
        ]
    )
    tok = AutoTokenizer.from_pretrained(
        str(model), local_files_only=True, trust_remote_code=args.trust_model_code
    )
    data = prepare(tok, args.data, args.per_task, args.dev, tasks)
    lengths = validate(data, policy)
    pool = candidates(policy, lengths)
    check(len(pool) >= policy["seeds"], "no feasible candidate pool")
    contract = dict(
        policy=policy,
        versions=docs,
        tokens_sha256=key(data),
        lengths=lengths,
        per_task=args.per_task,
        dev=args.dev,
        scoring_sha256=key(
            {
                x["id"]: {k: v for k, v in x.items() if k != "prompt_ids"}
                for x in data["test"]
            }
        ),
        test_ids={
            k: [x["id"] for x in data["test"] if x["task"] == k]
            for k in policy["max_new_tokens"]
        },
        model_id=args.model_id,
        trust_model_code=args.trust_model_code,
    )
    lock = out / "contract.json"
    if lock.exists():
        check(load(lock) == contract, "frozen inputs changed, use a new --out")
    else:
        check(not (out / "cases").exists(), "orphaned checkpoints, use new --out")
        save(lock, contract)
    save(
        out / "plan.json",
        dict(
            datasets=tasks,
            metrics={k: METRICS[k] for k in tasks},
            possible=len(pool),
            seeds=[
                dict(recipe=r, cr_bounds=limits(r, lengths))
                for r in initial(pool, policy["seeds"])
            ],
        ),
    )
    # Retain only minimal scoring inputs for offline re-evaluation.
    save(
        out / "scoring.json",
        {
            x["id"]: {k: v for k, v in x.items() if k != "prompt_ids"}
            for x in data["test"]
        },
    )
    return data, pool, contract


@contextlib.contextmanager
def server(args, policy, out):
    with tempfile.TemporaryDirectory(prefix="step5-") as tmp:
        work = Path(tmp).resolve()
        port = args.port
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
            port = sock.getsockname()[1]
        check(0 < port <= 65485, "invalid port or master port")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port + 50))
        engine = Live(port, work, policy)
        save(engine.ctrl, dict(mode="idle"))
        env = dict(os.environ, TMPDIR=str(work), TOKENIZERS_PARALLELISM="false")
        if args.trust_model_code:
            env["KVS_TRUST_CODE"] = "1"
        else:
            env.pop("KVS_TRUST_CODE", None)
        with (out / "server.log").open("a") as log:
            proc = subprocess.Popen(
                [
                    "bash",
                    str(ROOT / "serve.sh"),
                    str(port),
                    str(engine.ctrl),
                    str(args.model.resolve()),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            try:
                save(out / "service.json", dict(pid=proc.pid, port=port))
                deadline = time.monotonic() + policy["startup_s"]
                while True:
                    check(proc.poll() is None, "vLLM exited, inspect server.log")
                    if time.monotonic() > deadline:
                        raise TimeoutError("vLLM startup timeout")
                    try:
                        models = engine.request("/v1/models", timeout=4)
                    except OSError:
                        time.sleep(5)
                        continue
                    check(
                        [m["id"] for m in models["data"]] == ["step5"],
                        "unexpected model",
                    )
                    break
                yield engine
            finally:
                # Private process group created by this run only.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(35)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def report(out, obj):
    save(out / "result.json", obj)
    lines = ["# Step5 · " + obj["status"], ""]
    if "comparison" in obj:
        lines.extend(
            [
                f"Selected `{obj['selected']['id']}`. Accounted ratio range {obj['cr_min']:.4f}× to {obj['cr_max']:.4f}×.",
                "",
                "| Task and metric | n | Raw | Candidate | Relative drop | Drop (pp) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for k, v in obj["comparison"]["tasks"].items():
            lines.append(
                f"| {k} ({METRICS[k]}) | {v['n']} | {v['raw']:.5f} | {v['candidate']:.5f} | {v['relative_drop']:.2%} | {v['drop_pp']:.3f} |"
            )
        lines += [
            "",
            "Each task must stay within 3% relative loss. Sample scores only. No serving speed or model-wide equivalence claim.",
        ]
    if "error" in obj:
        lines += [
            "",
            obj["error"],
            "",
            "See progress.json, failure.log and server.log when present.",
        ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(obj["status"], out / "REPORT.md", flush=True)


def execute(args):
    out = args.out.resolve()
    if out == ROOT or ROOT in out.parents:
        print("BLOCKED: keep STEP5_OUT outside the source directory", file=sys.stderr)
        return 2
    try:
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        lock = (out / ".lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        print(f"BLOCKED: cannot lock STEP5_OUT: {exc}", file=sys.stderr)
        return 2
    if (out / "contract.json").is_file():
        frozen = load(out / "contract.json")
        requested = [x.strip().lower() for x in args.dataset.split(",")]
        if requested != list(frozen["policy"]["max_new_tokens"]):
            lock.close()
            print("BLOCKED: dataset changed. Use a fresh STEP5_OUT.", file=sys.stderr)
            return 2
    if (out / "result.json").exists():
        old = load(out / "result.json")
        if old["status"] in ("PASS", "NO_MATCH"):
            lock.close()
            print(
                "Existing final result. No new run started. Use a fresh --out for a new campaign.",
                flush=True,
            )
            from verify import audit

            try:
                return 0 if audit(out) == "PASS" else 3
            except Exception as exc:
                print(f"Verification failed: {exc}", file=sys.stderr)
                return 2
    job = dict(
        dataset_request=args.dataset,
        supervisor="runner.py",
        acceptance="python3 -B verify.py <output>",
        run_id=uuid.uuid4().hex,
        pid=os.getpid(),
        job_id=os.environ.get("SLURM_JOB_ID"),
        start=time.time(),
        command=args.action,
    )
    save(out / "run.json", job)
    save(out / ("attempt-" + job["run_id"] + ".json"), job)

    def interrupted(signum, frame):
        raise InterruptedError(f"Signal {signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    try:
        save(out / "result.json", dict(status="RUNNING", quality_accepted=False, **job))
        save(out / "progress.json", dict(stage="preflight"))
        policy = select(load(args.policy), args.dataset)
        job["datasets"] = list(policy["max_new_tokens"])
        print("Selected datasets:", ", ".join(job["datasets"]), flush=True)
        validate_policy(policy)
        data, pool, contract = preflight(args, out, policy)
        save(out / "progress.json", dict(stage="device_probe"))
        with (out / "device.log").open("a") as log:
            subprocess.run(
                [sys.executable, "-B", str(ROOT / "device_probe.py")],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=300,
            )
        result = dict(status="READY", quality_accepted=False)
        if args.action != "check":
            save(out / "progress.json", dict(stage="starting_server"))
            with server(args, policy, out) as live:
                result = Campaign(out, live, policy, data, pool).run(
                    args.action == "smoke", full_check=args.action == "all"
                )
        final = dict(**job, **result, contract=key(contract), finish=time.time())
        if result["status"] in ("PASS", "NO_MATCH"):
            check(
                manifest(
                    args.model,
                    args.data,
                    Path(os.getenv("STEP5_PLUGIN")) / "vllm_hcu"
                    if os.getenv("STEP5_PLUGIN")
                    else Path(importlib.util.find_spec("vllm_hcu").origin).parent,
                    policy["max_new_tokens"],
                ).items()
                <= contract["versions"].items(),
                "runtime source or data changed during search",
            )
            from verify import audit

            audit(out, final)
            save(
                out / "recipe.json",
                dict(
                    recipe=final["selected"]["recipe"],
                    status=final["status"],
                    quality_accepted=final["quality_accepted"],
                    contract=final["contract"],
                ),
            )
        report(out, final)
        return 3 if result["status"] == "NO_MATCH" else 0
    except Exception as e:
        with (out / "failure.log").open("a") as f:
            traceback.print_exc(file=f)
        report(
            out,
            dict(
                **job,
                status="BLOCKED",
                quality_accepted=False,
                error=f"{type(e).__name__}: {e}",
                finish=time.time(),
            ),
        )
        return 2
    finally:
        lock.close()


if __name__ == "__main__":
    os.umask(0o077)
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["check", "smoke", "run", "all"])
    for k in ("model", "data", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--model-id", required=True, help="Immutable checkpoint revision")
    ap.add_argument(
        "--dataset",
        default=os.getenv("STEP5_DATASET", "hotpotqa"),
        help="hotpotqa (default), humaneval, openmrcr or comma-separated list",
    )
    ap.add_argument("--policy", type=Path, default=ROOT / "policy.json")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--per-task", type=int, default=36)
    ap.add_argument("--dev", type=int, default=6)
    ap.add_argument("--trust-model-code", action="store_true")
    sys.exit(execute(ap.parse_args()))
