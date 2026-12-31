"""One exclusive vLLM instance, fresh request tags and strict packet receipts."""

import json
import math
import os
import time
import uuid
from urllib.request import ProxyHandler, Request, build_opener

from data import split_prompt
from hook.kvs_wire import KINDS, WINDOW, budget, check, nbytes, plan, ratios


def save(path, obj):
    tmp = path.with_suffix(".tmp-" + uuid.uuid4().hex)
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    os.replace(tmp, path)


def load(path):
    return json.loads(path.read_text())


def verify_bytes(rows, r, n):
    check(
        len(rows) == 8
        and {(x["pp"], x["tp"]) for x in rows}
        == {(p, t) for p in range(2) for t in range(4)},
        "missing rank",
    )
    raw = wire = 0
    for row in rows:
        check(row["recipe"] == r and row["length"] == n, "stale rank")
        expected = {k: [0, 0, 0] for k in KINDS}
        for lid in range(46 * row["pp"], 46 * (row["pp"] + 1)):
            for k in KINDS[2:] if lid % 4 == 3 else KINDS[:2]:
                count, width = (
                    (n // 8, 256)
                    if k == "dsa"
                    else (WINDOW if k.startswith("swa") else n, 192)
                )
                bits, axis = plan(r, lid, row["tp"], k)
                a = expected[k]
                a[0] += count * width
                a[1] += nbytes(count, width, bits, axis)
                a[2] += 1
        check(row["stats"] == expected, "layer counts or packet lengths differ")
        for a, b, _ in row["stats"].values():
            raw += a
            wire += b
    check((raw, wire) == budget(r, n), "unexpected byte totals")
    return dict(raw=raw, wire=wire, ratios=ratios(raw, wire), ranks=rows)


def validate_kl(k, s, build):
    n = len(s["prompt_ids"])
    check(
        k["mode"] == ("build_ref" if build else "eval_kl")
        and k["positions"] == len(s["cont_ids"]) - 1,
        "incorrect KL position count",
    )
    check(
        n - 64 <= k["n_comp_cached"] <= n
        and k["n_tok_sched"] == n + len(s["cont_ids"]) - k["n_comp_cached"],
        "KL prefix miss",
    )
    for val in [k["mean_kl"]] + (
        [k["retrieval_kl"]] if s["is_retrieval"] and not build else []
    ):
        check(math.isfinite(val) and val >= 0, "invalid KL")


class Live:
    def __init__(self, port, work, policy):
        self.base = f"http://127.0.0.1:{port}"
        self.work = work
        self.ctrl = work / "control.json"
        self.policy = policy
        self.opener = build_opener(ProxyHandler({}))
        self.refs = {}

    def request(self, path, body=None, timeout=None):
        req = Request(
            self.base + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"},
        )
        with self.opener.open(req, timeout=timeout or self.policy["timeout_s"]) as f:
            check(f.status == 200, "vLLM status")
            data = f.read()
            return json.loads(data) if data and path != "/reset_prefix_cache" else {}

    def complete(self, prompt, count, **control):
        save(self.ctrl, dict(out_dir=str(self.work), **control))
        try:
            out = self.request(
                "/v1/completions",
                dict(
                    model="step5",
                    prompt=prompt,
                    max_tokens=count,
                    temperature=0.0,
                    seed=2026,
                    ignore_eos=(count == 1),
                ),
            )
            check(len(out["choices"]) == 1, "completion count")
            return out["choices"][0]
        finally:
            save(self.ctrl, {"mode": "idle"})

    def receipts(self, tag, names):
        until = time.monotonic() + 8
        while True:
            errors = list(self.work.glob(f"err_*{tag}*.txt"))
            if errors:
                raise RuntimeError(errors[0].read_text()[-1600:])
            if all((self.work / name).exists() for name in names):
                rows = [load(self.work / name) for name in names]
                check(all(x["tag"] == tag for x in rows), "stale receipt")
                return rows
            if time.monotonic() > until:
                raise TimeoutError(
                    "missing hook receipts: "
                    + str([n for n in names if not (self.work / n).exists()])
                )
            time.sleep(0.1)

    def evaluate(self, row, r=None, build=False):
        tag = uuid.uuid4().hex
        self.request("/reset_prefix_cache", {})
        kl = "cont_ids" in row
        p = row["prompt_ids"]
        n = len(p) if kl else split_prompt(row)
        self.complete(
            p[:n],
            1,
            tag=tag,
            mode="compress" if r else "prefill",
            recipe=r,
            trigger_seq_len=n,
        )
        audit = {}
        if r:
            rows = self.receipts(
                tag,
                [f"bytes_{tag}_pp{i}_r{j}.json" for i in range(2) for j in range(4)],
            )
            audit = verify_bytes(rows, r, n)
        if kl:
            if build:
                self.refs[row["id"]] = self.work / (tag + ".pt")
            ref = self.refs[row["id"]]
            self.complete(
                p + row["cont_ids"],
                1,
                tag=tag,
                mode="continuation_kl",
                build_ref=build,
                ref_path=str(ref),
                cont_len=len(row["cont_ids"]),
                topk=128,
                ans_start=row.get("ans_start", 0),
                ans_end=row.get("ans_end", len(row["cont_ids"]) - 1),
                is_retrieval=row["is_retrieval"],
            )
            (k,) = self.receipts(tag, [f"kl_{tag}.json"])
            validate_kl(k, row, build)
            return dict(
                prefix_tokens=n,
                kl=k["mean_kl"],
                ret=k.get("retrieval_kl"),
                cached=k["n_comp_cached"],
                **audit,
            )
        res = self.complete(
            p, self.policy["max_new_tokens"][row["task"]], mode="hit", tag=tag
        )
        (hit,) = self.receipts(tag, [f"hit_{tag}.json"])
        check(n - 64 <= hit["cached"] <= n, "generation prefix miss")
        check(res["finish_reason"] in ("length", "stop"), "invalid finish_reason")
        return dict(
            prefix_tokens=n,
            text=res["text"],
            finish=res["finish_reason"],
            cached=hit["cached"],
            **audit,
        )
