"""Synthetic, offline only. No network, model downloads or device allocation."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import backend
import data
import runner
import search
import space
import verify
from hook import hook_impl, kvs_kl
from hook import kvs_wire as wire

ROOT = Path(__file__).resolve().parent
ALL = backend.load(ROOT / "policy.json")
P = data.select(ALL, "openmrcr,hotpotqa")
PAIR = tuple(P["max_new_tokens"])
torch.set_num_threads(1)


class Tokenizer:
    def apply_chat_template(self, messages, **kw):
        return messages[-1]["content"] + "<think>"

    def encode(self, text, **kw):
        return list(text.encode())

    def decode(self, ids, **kw):
        return bytes(ids).decode()


def inputs(folder):
    for k in PAIR:
        with (folder / (k + ".jsonl")).open("w") as f:
            for i in range(16):
                msg = str(i) + ("x" * (4900 + i * 64))
                obj = dict(
                    prompt=json.dumps([dict(role="user", content=msg)]),
                    answer="abc-body",
                    random_string_to_prepend="abc-",
                    context=msg,
                    input="?",
                    answers=["yellow"],
                )
                print(json.dumps(obj), file=f)
    return data.prepare(Tokenizer(), folder, 12, 4, PAIR)


def mock_ranks(recipe, n, tag="fake"):
    ranks = []
    for pp in range(2):
        for tp in range(4):
            stats = {k: [0, 0, 0] for k in wire.KINDS}
            for layer in range(46 * pp, 46 * (pp + 1)):
                for k in wire.KINDS[2:] if layer % 4 == 3 else wire.KINDS[:2]:
                    size, width = (
                        (n // 8, 256)
                        if k == "dsa"
                        else (576 if k.startswith("swa") else n, 192)
                    )
                    bits, axis = wire.plan(recipe, layer, tp, k)
                    stats[k][0] += size * width
                    stats[k][1] += wire.nbytes(size, width, bits, axis)
                    stats[k][2] += 1
            ranks.append(
                dict(pp=pp, tp=tp, length=n, stats=stats, recipe=recipe, tag=tag)
            )
    return ranks


class Fake:
    def __init__(self, mode="ok"):
        self.mode = mode
        self.count = 0

    def evaluate(self, row, r=None, build=False):
        self.count += 1
        n = len(row["prompt_ids"]) if "cont_ids" in row else data.split_prompt(row)
        out = dict(prefix_tokens=n, cached=n)
        if r:
            n = len(row["prompt_ids"]) if "cont_ids" in row else data.split_prompt(row)
            a, b = wire.budget(r, n)
            out.update(
                raw=a, wire=b, ratios=list(wire.ratios(a, b)), ranks=mock_ranks(r, n)
            )
        if "cont_ids" in row:
            kl = 0.2 if r and self.mode != "noop" else 0.0
            if self.mode == "nan":
                kl = float("nan")
            return dict(kl=kl, ret=kl if row["is_retrieval"] else None, **out)
        txt = row.get("gold", "yellow")
        if r and self.mode == "fail" and row["task"] == "hotpotqa":
            txt = "blue"
        if self.mode == "badraw":
            txt = ""
        return dict(text=txt, finish="stop", **out)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.d = inputs(Path(tmp))
        cls.lengths = data.validate(cls.d, P)
        cls.pool = space.candidates(P, cls.lengths)
        cls.r = space.initial(cls.pool, 1)[0]

    def test_data(self):
        self.assertEqual(len(self.d["test"]), 24)
        self.assertTrue(bytes(self.d["test"][0]["prompt_ids"]).endswith(b"</think>\n"))
        d = copy.deepcopy(self.d)
        d["test"][0] = d["dev"][0]
        with self.assertRaises(ValueError):
            data.validate(d, P)
        self.assertEqual(data.score(self.d["test"][0], "body"), 0)
        self.assertEqual(data.score(self.d["test"][-1], "yellowish"), 0)

    def test_ratios(self):
        self.assertEqual(wire.budget(self.r, 4096)[0] + 4 * 23 * 7168, 218468352)
        first = space.initial(self.pool, P["seeds"])
        all_r = first + space.refine(self.pool, first, 6)
        self.assertEqual(len(set(map(space.key, all_r))), 18)
        for r in all_r:
            lo, hi = space.limits(r, self.lengths)
            self.assertTrue(4.5 <= lo <= hi <= 5.845)
        with self.assertRaises(ValueError):
            search.validate_policy(dict(P, max_relative_drop=0.031))

    def test_codec(self):
        for n, d in [(576, 192), (4096, 192), (168, 256), (512, 256), (320, 192)]:
            for b in range(5):
                for axis in ("row", "channel"):
                    x = torch.randn(n, d).to(torch.float8_e4m3fn).view(torch.uint8)
                    packet = wire.encode(x, b, axis, 1.0)
                    result = wire.decode(packet.clone())
                    self.assertEqual(len(packet), wire.nbytes(n, d, b, axis))
                    self.assertTrue(torch.equal(result, wire.decode(packet)))
                    self.assertEqual(result.shape, x.shape)
                    self.assertLess(
                        (
                            result.view(torch.float8_e4m3fn).float()
                            - x.view(torch.float8_e4m3fn).float()
                        )
                        .square()
                        .mean()
                        .item(),
                        0.46,
                    )
                    with self.assertRaises(ValueError):
                        wire.decode(packet[:-1])
        x = torch.zeros(576, 192, dtype=torch.uint8)
        self.assertFalse(wire.decode(wire.encode(x, 2, "channel", 1.0)).any())
        x[0, 0] = 127
        with self.assertRaises(ValueError):
            wire.decode(wire.encode(x, 2, "channel", 1.0))

    def test_old_failure_modes(self):
        for mode in ("nan", "badraw", "noop"):
            with tempfile.TemporaryDirectory() as t:
                with self.assertRaises(ValueError):
                    search.Campaign(Path(t), Fake(mode), P, self.d, self.pool).run()

    def test_end_to_end_and_resume(self):
        for mode in ("ok", "fail"):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                f = Fake(mode)
                s = search.Campaign(out, f, P, self.d, self.pool)
                result = s.run()
                self.assertEqual(
                    result["status"], "NO_MATCH" if mode == "fail" else "PASS"
                )
                self.assertEqual(result["evaluated"], 18)
                self.assertTrue(result["selected"]["full"]["mean_kl"] > 0.15)
                gold = {
                    x["id"]: {k: v for k, v in x.items() if k != "prompt_ids"}
                    for x in self.d["test"]
                }
                contract = dict(
                    policy=P,
                    per_task=12,
                    dev=4,
                    scoring_sha256=space.key(gold),
                    test_ids={
                        k: [x["id"] for x in self.d["test"] if x["task"] == k]
                        for k in PAIR
                    },
                )
                backend.save(out / "contract.json", contract)
                backend.save(out / "scoring.json", gold)
                backend.save(
                    out / "result.json", dict(result, contract=space.key(contract))
                )
                exported = dict(
                    recipe=result["selected"]["recipe"],
                    status=result["status"],
                    quality_accepted=result["quality_accepted"],
                    contract=space.key(contract),
                )
                backend.save(out / "recipe.json", exported)
                self.assertEqual(verify.audit(out), result["status"])
                backend.save(out / "recipe.json", dict(exported, recipe={}))
                with self.assertRaisesRegex(ValueError, "exported recipe"):
                    verify.audit(out)
                backend.save(out / "recipe.json", exported)
                freeze = backend.load(out / "holdout_lock.json")
                backend.save(out / "holdout_lock.json", dict(freeze, created_ns=10**30))
                with self.assertRaises(ValueError):
                    verify.audit(out)
                backend.save(out / "holdout_lock.json", freeze)
                f.count = 0
                self.assertEqual(
                    search.Campaign(out, f, P, self.d, self.pool).run(), result
                )
                self.assertEqual(f.count, 17)
                self.assertEqual(list((out / "cases").glob("*.tmp-*")), [])
                p = next((out / "cases").glob("*.json"))
                broken = backend.load(p)
                broken["digest"] = "abc"
                backend.save(p, broken)
                with self.assertRaises(ValueError):
                    search.Campaign(out, f, P, self.d, self.pool).run()

    def test_interrupted_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            f = Fake()
            evaluate = f.evaluate

            def stop(*args, **kw):
                if f.count == 25:
                    raise TimeoutError("test interruption")
                return evaluate(*args, **kw)

            f.evaluate = stop
            with self.assertRaises(TimeoutError):
                search.Campaign(out, f, P, self.d, self.pool).run()
            before = {p: p.read_bytes() for p in (out / "cases").glob("*.json")}
            self.assertEqual(len(before), 8)
            result = search.Campaign(out, Fake(), P, self.d, self.pool).run()
            self.assertEqual(result["status"], "PASS")
            self.assertTrue(all(path.read_bytes() == v for path, v in before.items()))

    def test_default_and_humaneval(self):
        import gzip

        import code_eval

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs(root)
            (root / "openmrcr.jsonl").unlink()
            single = data.prepare(Tokenizer(), root, 12, 4)
            self.assertEqual({x["task"] for x in single["test"]}, {"hotpotqa"})
            (root / "hotpotqa.jsonl").unlink()
            with gzip.open(root / "HumanEval.jsonl.gz", "wt", encoding="utf8") as f:
                for i in range(16):
                    row = dict(
                        task_id=f"HumanEval/{i}",
                        prompt=f'def f(x):\n    """Add one. Example {i}."""\n',
                        entry_point="f",
                        test="def check(candidate):\n    assert candidate(8) == 9",
                        canonical_solution="NEVER_EXPOSE_SOLUTION",
                    )
                    print(json.dumps(row), file=f)
            code = data.prepare(Tokenizer(), root, 12, 4, ("humaneval",))
            prompt = bytes(code["test"][0]["prompt_ids"]).decode()
            self.assertNotIn("NEVER_EXPOSE", prompt)
            self.assertNotIn("assert candidate", prompt)
            self.assertIn("def f(x)", prompt)
            for task, work in [("HotpotQA", single), ("HumanEval", code)]:
                out = root / task
                out.mkdir()
                policy = data.select(ALL, task)
                k = task.lower()
                lengths = data.validate(work, policy)
                pool = space.candidates(policy, lengths)
                gold = {
                    x["id"]: {a: b for a, b in x.items() if a != "prompt_ids"}
                    for x in work["test"]
                }
                contract = dict(
                    policy=policy,
                    versions={"sandbox": {"image": "stub"}},
                    per_task=12,
                    dev=4,
                    scoring_sha256=space.key(gold),
                    test_ids={k: list(gold)},
                )
                backend.save(out / "contract.json", contract)
                backend.save(out / "scoring.json", gold)
                with (
                    patch.object(code_eval, "sandbox", return_value={"image": "stub"}),
                    patch.object(code_eval, "run_program", return_value=1.0) as grader,
                ):
                    result = search.Campaign(out, Fake(), policy, work, pool).run()
                    self.assertEqual(set(result["comparison"]["tasks"]), {k})
                    self.assertEqual(
                        verify.audit(out, dict(result, contract=space.key(contract))),
                        "PASS",
                    )
                    self.assertEqual(grader.call_count, 64 if k == "humaneval" else 0)
                if k == "humaneval":
                    with (
                        patch.object(
                            code_eval, "sandbox", return_value={"image": "different"}
                        ),
                        self.assertRaisesRegex(ValueError, "environment changed"),
                    ):
                        verify.audit(out, dict(result, contract=space.key(contract)))
            with self.assertRaises(ValueError):
                data.select(ALL, "unknown")
            with self.assertRaises(ValueError):
                data.select(ALL, "hotpotqa,hotpotqa")

    def test_grader_worker(self):
        # Only static arithmetic fixtures in this test. Production completions
        # always require a container and are never accepted as selftest input.
        import subprocess

        import code_eval

        row = dict(
            prompt='def add(x):\n    """Add one."""\n',
            entry_point="add",
            test="def check(candidate):\n    assert candidate(3)==4",
        )
        for text, expected in [
            ("```python\ndef add(x):\n    return x + 1\n```", "PASS"),
            ("    return x + 1", "PASS"),
            ("def add(x):\n    return x - 1", "FAIL"),
            ("raise SystemExit(0)", "FAIL"),
            ("not valid python !", "FAIL"),
        ]:
            program = code_eval.program(row, text)
            p = subprocess.run(
                [sys.executable, "-I", "-B", "-S", "-c", code_eval.WORKER],
                input=json.dumps(program),
                text=True,
                capture_output=True,
                timeout=12,
                check=True,
            )
            self.assertEqual(p.stdout.strip(), expected)

    def test_sandbox_errors(self):
        import code_eval

        with (
            patch.object(
                code_eval,
                "sandbox",
                return_value={"runtime": "docker", "image": "fixture"},
            ),
            patch.object(code_eval.subprocess, "run") as run,
        ):
            run.return_value = NS(returncode=0, stdout="FAIL", stderr="")
            self.assertEqual(code_eval.run_program("assert False"), 0.0)
            cmd = run.call_args.args[0]
            for flag in (
                "--network=none",
                "--read-only",
                "--pull=never",
                "--cap-drop=ALL",
                "--user=65534:65534",
            ):
                self.assertIn(flag, cmd)
            run.return_value = NS(
                returncode=125, stdout="", stderr="container unavailable"
            )
            with self.assertRaisesRegex(ValueError, "container unavailable"):
                code_eval.run_program("assert True")

    def test_raw_generation_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(
                search.Campaign(Path(tmp), Fake(), P, self.d, self.pool).run(True)[
                    "status"
                ],
                "SMOKE_OK",
            )
            with self.assertRaises(ValueError):
                search.Campaign(Path(tmp), Fake("badraw"), P, self.d, self.pool).run(
                    True
                )

    def test_relative_not_points(self):
        def pair(x):
            return {k: dict(score=x, n=20) for k in PAIR}

        self.assertTrue(search.compare(pair(0.5), pair(0.485), P)["passed"])
        self.assertFalse(search.compare(pair(0.5), pair(0.48), P)["passed"])
        self.assertFalse(
            search.compare(
                pair(0.7), dict(pair(0.8), hotpotqa=dict(score=0.67, n=20)), P
            )["passed"]
        )

    def test_kl(self):
        x = torch.randn(12, 256)
        ref = kvs_kl.compute_ref_topk(x)
        self.assertLess(kvs_kl.topk_ghost_kl(x, *ref).max().item(), 1e-5)
        self.assertGreater(kvs_kl.topk_ghost_kl(-x, *ref).mean().item(), 0.1)
        s = self.d["slices"][0]
        k = dict(
            mode="eval_kl",
            positions=255,
            n_comp_cached=4032,
            n_tok_sched=320,
            mean_kl=0.0,
        )
        backend.validate_kl(k, s, False)
        with self.assertRaises(ValueError):
            backend.validate_kl(dict(k, n_comp_cached=0), s, False)

    def test_hook_all_ranks(self):
        # Exercise both PP stages, NHD, HND, DSA, and scatter to real CPU tensors.
        def block(*shape):
            return torch.randn(*shape).to(torch.float8_e4m3fn).view(torch.uint8)

        rows = []
        n = 4096
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"kvs_wire": wire}),
        ):
            for pp in range(2):
                for tp in range(4):
                    layers = {}
                    indexers = {}
                    for lid in range(46 * pp, 46 * (pp + 1)):
                        if lid % 4 == 3:
                            layers[lid] = {
                                "both": dict(tensor=block(64, 1, 64, 384), gid=0)
                            }
                            indexers[f"model.layers.{lid}.self_attn.attn"] = NS(
                                slot=0,
                                state=NS(
                                    summary=[
                                        block(512, 1, 256).view(torch.float8_e4m3fn)
                                    ],
                                    regions_per_page=8,
                                    geometry=NS(region_size=8),
                                ),
                            )
                        else:
                            layers[lid] = {
                                k: dict(tensor=block(64, 64, 1, 192), gid=0)
                                for k in ("k", "v")
                            }
                    runner = NS(
                        pp_rank=pp,
                        tp_rank=tp,
                        _kvs_last_bt=[torch.arange(64).view(1, -1)],
                    )
                    ctrl = dict(
                        mode="compress",
                        tag="test",
                        trigger_seq_len=n,
                        out_dir=tmp,
                        recipe=self.r,
                    )
                    sched = NS(num_scheduled_tokens={"req": n})
                    swa = layers[46 * pp]["k"]["tensor"]
                    before = swa.clone()
                    with patch.object(
                        hook_impl, "_discover_caches", return_value=(layers, indexers)
                    ):
                        hook_impl.handle_after_execute(runner, sched, ctrl)
                    self.assertTrue(torch.equal(before[:-9], swa[:-9]))
                    self.assertFalse(torch.equal(before[-9:], swa[-9:]))
                    rows.append(
                        backend.load(Path(tmp) / f"bytes_test_pp{pp}_r{tp}.json")
                    )
        backend.verify_bytes(rows, self.r, n)
        with self.assertRaises(ValueError):
            backend.verify_bytes(rows[:-1], self.r, n)
        rows[0]["stats"]["swa_k"][1] += 1
        with self.assertRaises(ValueError):
            backend.verify_bytes(rows, self.r, n)

    def test_two_phase_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = backend.Live(1, Path(tmp), P)

            def completion(path, body):
                if path == "/reset_prefix_cache":
                    return {}
                c = backend.load(live.ctrl)
                t = c["tag"]
                if c["mode"] == "compress":
                    for row in mock_ranks(c["recipe"], c["trigger_seq_len"], t):
                        backend.save(
                            live.work / f"bytes_{t}_pp{row['pp']}_r{row['tp']}.json",
                            row,
                        )
                if c["mode"] == "continuation_kl":
                    n = len(body["prompt"]) - c["cont_len"]
                    backend.save(
                        live.work / f"kl_{t}.json",
                        dict(
                            mode="build_ref" if c["build_ref"] else "eval_kl",
                            tag=t,
                            positions=c["cont_len"] - 1,
                            n_comp_cached=n,
                            n_tok_sched=c["cont_len"],
                            mean_kl=0.0,
                        ),
                    )
                if c["mode"] == "hit":
                    n = (len(body["prompt"]) // 64 - 1) * 64
                    backend.save(live.work / f"hit_{t}.json", dict(tag=t, cached=n))
                return {"choices": [dict(text="ok", finish_reason="stop")]}

            with patch.object(live, "request", side_effect=completion):
                live.evaluate(self.d["slices"][0], build=True)
                self.assertEqual(live.evaluate(self.d["slices"][0], self.r)["kl"], 0)
                self.assertEqual(live.evaluate(self.d["dev"][0], self.r)["text"], "ok")

    def test_startup_hook(self):
        # Exercise Python startup, lazy module patching and receipt creation in
        # an isolated interpreter with only a minimal vendor-shaped fixture.
        import os
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "vllm_hcu/v1"
            package.mkdir(parents=True)
            (package.parent / "__init__.py").touch()
            (package / "__init__.py").touch()
            (package / "step5_execution.py").write_text(
                "def execute_model(self, scheduler_output):\n    return 17\n"
            )
            ctrl = root / "ctrl.json"
            backend.save(ctrl, dict(mode="hit", tag="start", out_dir=tmp))
            env = dict(
                os.environ,
                KVS_CTRL_FILE=str(ctrl),
                PYTHONPATH=os.pathsep.join([str(ROOT / "hook"), tmp]),
            )
            code = """
from types import SimpleNamespace as NS
from vllm_hcu.v1.step5_execution import execute_model
runner = NS(pp_rank=1, tp_rank=0)
request = NS(req_id="abc", num_computed_tokens=4096)
sched = NS(num_scheduled_tokens={"abc": 64}, scheduled_new_reqs=[request])
assert execute_model._kvs_wrapped and execute_model(runner, sched) == 17
"""
            subprocess.run(
                [sys.executable, "-B", "-c", code],
                env=env,
                cwd=tmp,
                check=True,
                timeout=90,
            )
            self.assertEqual(backend.load(root / "hit_start.json")["cached"], 4096)

    def test_error_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            live = backend.Live(1, Path(tmp), P)
            (Path(tmp) / "err_foo_pp1_r0.txt").write_text("failed hook")
            with self.assertRaisesRegex(RuntimeError, "failed hook"):
                live.receipts("foo", ["none"])
            with patch.object(live, "request", side_effect=TimeoutError):
                with self.assertRaises(TimeoutError):
                    live.complete([1], 1, mode="compress")
            self.assertEqual(backend.load(live.ctrl), {"mode": "idle"})

    def test_supervisor(self):
        import contextlib
        import os
        import subprocess

        # Exercise the supervisor and final CLI from a private temporary run.
        for mode, code in (("ok", 0), ("fail", 3)):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                gold = {
                    x["id"]: {k: v for k, v in x.items() if k != "prompt_ids"}
                    for x in self.d["test"]
                }
                contract = dict(
                    policy=P,
                    versions={"mock": "v1"},
                    per_task=12,
                    dev=4,
                    scoring_sha256=space.key(gold),
                    test_ids={
                        k: [x["id"] for x in self.d["test"] if x["task"] == k]
                        for k in PAIR
                    },
                )
                backend.save(out / "contract.json", contract)
                backend.save(out / "scoring.json", gold)
                a = NS(
                    dataset="openmrcr,hotpotqa",
                    action="check",
                    out=out,
                    policy=ROOT / "policy.json",
                    data=out,
                    model=out,
                )
                with (
                    patch.dict(os.environ, {"STEP5_PLUGIN": tmp}),
                    patch.object(
                        runner, "preflight", return_value=(self.d, self.pool, contract)
                    ),
                    patch.object(runner, "manifest", return_value={"mock": "v1"}),
                    patch.object(
                        runner,
                        "server",
                        side_effect=lambda *args, mode=mode: contextlib.nullcontext(
                            Fake(mode)
                        ),
                    ),
                    patch.object(runner.subprocess, "run"),
                    patch("builtins.print"),
                ):
                    for action, status, expected in (
                        ("check", "READY", 0),
                        ("smoke", "SMOKE_OK", 0),
                        (
                            "all" if code == 0 else "run",
                            "PASS" if code == 0 else "NO_MATCH",
                            code,
                        ),
                    ):
                        a.action = action
                        self.assertEqual(runner.execute(a), expected)
                        self.assertEqual(
                            backend.load(out / "result.json")["status"], status
                        )
                    self.assertEqual(runner.execute(a), code)
                a.dataset = "humaneval"
                with patch("sys.stderr"):
                    self.assertEqual(runner.execute(a), 2)
                proc = subprocess.run(
                    ["bash", str(ROOT / "run.sh"), "verify"],
                    cwd=tmp,
                    env=dict(os.environ, STEP5_OUT=tmp),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(proc.returncode, code, proc.stderr)
                self.assertIn("Verified", proc.stdout)

    def test_blocked_report(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                runner, "preflight", side_effect=RuntimeError("missing weights")
            ),
        ):
            a = NS(
                dataset="openmrcr,hotpotqa",
                action="check",
                out=Path(tmp),
                policy=ROOT / "policy.json",
            )
            with patch("builtins.print"):
                self.assertEqual(runner.execute(a), 2)
            self.assertEqual(backend.load(a.out / "result.json")["status"], "BLOCKED")
            self.assertIn("missing weights", (a.out / "REPORT.md").read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
