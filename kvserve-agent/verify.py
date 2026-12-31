"""Offline verification of a completed run and its per-request evidence."""

import math
import subprocess
import sys
from pathlib import Path
from statistics import mean

from backend import load, verify_bytes
from data import score
from hook.kvs_wire import check, ratios
from search import compare, validate_policy
from space import key


def audit(out, result=None):
    c = load(out / "contract.json")
    p = c["policy"]
    validate_policy(p)
    tasks = set(p["max_new_tokens"])
    check(tasks == set(c["test_ids"]), "dataset mismatch")
    if "humaneval" in tasks:
        import code_eval

        check(
            code_eval.sandbox() == c["versions"]["sandbox"],
            "HumanEval environment changed",
        )
    published = result is None
    if published:
        result = load(out / "result.json")
    check(
        result["status"] in ("PASS", "NO_MATCH") and result["contract"] == key(c),
        "incomplete or mismatched contract",
    )
    chosen = load(out / "selection.json")
    check(
        chosen == result["selected"] and chosen["id"] == key(chosen["recipe"])[:16],
        "selection mismatch",
    )
    check(
        not published
        or load(out / "recipe.json")
        == dict(
            recipe=chosen["recipe"],
            status=result["status"],
            quality_accepted=result["quality_accepted"],
            contract=result["contract"],
        ),
        "exported recipe mismatch",
    )
    smoke = load(out / "smoke.json")
    check(
        len(smoke["raw_kl"]) == 8
        and all(0 <= x <= p["max_self_kl"] for x in smoke["raw_kl"]),
        "Raw drift",
    )
    probe = smoke["probe_result"]
    check(
        math.isfinite(probe["kl"]) and probe["kl"] >= p["min_probe_kl"], "no-op probe"
    )
    verify_bytes(probe["ranks"], smoke["probe"], probe["ranks"][0]["length"])
    frozen = load(out / "holdout_lock.json")
    gold = load(out / "scoring.json")
    check(
        key(gold) == c["scoring_sha256"] and frozen["id"] == key(chosen),
        "frozen data/selection mismatch",
    )
    measured = []
    seen = set()
    answers = {}
    for file in (out / "cases").glob("*.json"):
        item = load(file)
        ident = item["id"]
        r = item["result"]
        check(
            file.stem == key(ident) and item["digest"] == key(r),
            "broken case " + file.name,
        )
        cid = ident["candidate"]
        if ident["recipe"] is not None:
            check(cid == key(ident["recipe"])[:16], "recipe mismatch")
            n = r["ranks"][0]["length"]
            v = verify_bytes(r["ranks"], ident["recipe"], n)
            check((v["raw"], v["wire"]) == (r["raw"], r["wire"]), "byte count mismatch")
            check(n == r["prefix_tokens"], "prefix length mismatch")
            if cid == chosen["id"]:
                measured.extend(ratios(r["raw"], r["wire"]))
        else:
            check(cid == "raw", "raw mismatch")
        check(
            r["prefix_tokens"] - 64 <= r["cached"] <= r["prefix_tokens"], "prefix miss"
        )
        if ident["stage"] == "test":
            check(cid in ("raw", chosen["id"]), "unselected holdout evaluation")
            check(
                item["frozen"] == frozen["id"]
                and item["created_ns"] >= frozen["created_ns"],
                "holdout seen before freeze",
            )
            txt = r["text"].strip()
            invalid = (
                r["finish"] != "stop"
                or not txt
                or "<think>" in txt
                or "</think>" in txt
            )
            val = 0.0 if invalid else score(gold[ident["case"]], r["text"])
            check(
                val == r["task_score"] and invalid == r["invalid"],
                "answer score mismatch",
            )
            answers[cid, ident["case"]] = (val, int(invalid))
        seen.add((cid, ident["case"], ident["stage"]))
    check(
        len(measured) == 2 * (8 + len(tasks) * (c["dev"] + c["per_task"])),
        "partial winner",
    )
    check(len(answers) == 2 * len(tasks) * c["per_task"], "partial final evaluation")
    check(len(seen) == result["unique_cases"], "missing case")
    check(
        p["cr_min"] <= min(measured) == result["cr_min"]
        and result["cr_max"] == max(measured) <= p["cr_max"],
        "compression ratio mismatch",
    )
    raw = load(out / "raw_test.json")
    candidate = load(out / "candidate_test.json")
    check(set(raw) == set(candidate) == tasks, "wrong tasks")
    for group, cid in ((raw, "raw"), (candidate, chosen["id"])):
        for k, row in group.items():
            check(row["ids"] == raw[k]["ids"] == c["test_ids"][k], "unpaired tasks")
            scores = [answers[cid, i][0] for i in row["ids"]]
            check(
                row["bad"] == sum(answers[cid, i][1] for i in row["ids"]),
                "invalid output count",
            )
            check(
                len(scores) == row["n"] == c["per_task"]
                and scores == row["per_item"]
                and mean(scores) == row["score"],
                "task score mismatch",
            )
            check(all(0 <= x <= 1 for x in scores), "out-of-range task score")
            if cid == "raw":
                check(row["bad"] / len(scores) <= p["max_bad_fraction"], "invalid Raw")
    decision = compare(raw, candidate, p)
    check(
        decision == result["comparison"]
        and decision["passed"]
        == result["quality_accepted"]
        == (result["status"] == "PASS"),
        "verdict mismatch",
    )
    return result["status"]


if __name__ == "__main__":
    try:
        status = audit(Path(sys.argv[1]))
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        sys.exit(2)
    print("Verified", status)
    sys.exit(0 if status == "PASS" else 3)
