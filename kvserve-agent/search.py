"""Staged search. The only quality acceptance condition is paired task score."""

import math
import time
from statistics import mean

from backend import load, save
from data import TASKS, score, split_prompt
from hook.kvs_wire import budget, check, ratios
from space import initial, key, refine


def validate_policy(p):
    check(
        p["max_new_tokens"] and set(p["max_new_tokens"]) <= set(TASKS),
        "bad task selection",
    )
    check(4.5 <= p["cr_min"] <= p["cr_max"] <= 5.845, "ratio target outside contract")
    check(0 <= p["max_relative_drop"] <= 0.03, "relative drop must be <= 3%")
    check(
        0 < p["raw_min_score"] <= 1 and 0 <= p["max_bad_fraction"] < 1,
        "invalid raw gate",
    )
    check(0 <= p["max_self_kl"] < p["min_probe_kl"], "KL sanity gates")
    check(
        all(
            type(p[k]) is int and p[k] > 0
            for k in ("seeds", "neighbors", "finalists", "timeout_s", "startup_s")
        ),
        "invalid search budget",
    )
    check(
        all(
            type(p["max_new_tokens"][k]) is int and 1 <= p["max_new_tokens"][k] <= 2048
            for k in p["max_new_tokens"]
        ),
        "token budget",
    )


def compare(raw, comp, p):
    by_task = {}
    for k in p["max_new_tokens"]:
        a, b = raw[k]["score"], comp[k]["score"]
        check(
            a >= p["raw_min_score"] and raw[k]["n"] == comp[k]["n"] and a > 0,
            "invalid raw denominator",
        )
        by_task[k] = dict(
            n=raw[k]["n"],
            raw=a,
            candidate=b,
            relative_drop=1 - b / a,
            drop_pp=100 * (a - b),
        )
    passed = all(
        v["relative_drop"] <= p["max_relative_drop"] + 1e-12 for v in by_task.values()
    )
    return dict(
        tasks=by_task,
        passed=passed,
        worst_drop=max(v["relative_drop"] for v in by_task.values()),
    )


def reduce_kl(results):
    vals = [r["kl"] for r in results]
    retrieval = [r["ret"] for r in results if r.get("ret") is not None]
    check(
        len(retrieval) > 0
        and all(math.isfinite(v) and v >= 0 for v in vals + retrieval),
        "bad KL",
    )
    return dict(
        mean_kl=mean(vals),
        retrieval_kl=mean(retrieval),
        peak_kl=max(vals),
        rank_loss=mean(vals) + 0.5 * mean(retrieval) + 0.1 * max(vals),
    )


class Campaign:
    def __init__(self, out, engine, policy, data, pool):
        self.out, self.engine, self.p, self.data, self.pool = (
            out,
            engine,
            policy,
            data,
            pool,
        )
        self.cache = out / "cases"
        self.cache.mkdir(exist_ok=True)
        self.slices = data["slices"]
        self.table = {}
        self.freeze = None
        self.progress = 0

    def stage(self, name, **extra):
        save(
            self.out / "progress.json",
            dict(stage=name, completed=self.progress, **extra),
        )

    def once(self, stage, row, recipe):
        cid = key(recipe)[:16] if recipe else "raw"
        ident = dict(candidate=cid, recipe=recipe, case=row["id"], stage=stage)
        f = self.cache / (key(ident) + ".json")
        self.stage(stage, candidate=cid, case=row["id"])
        if f.exists():
            pack = load(f)
            check(
                pack["id"] == ident and key(pack["result"]) == pack["digest"],
                "corrupt checkpoint",
            )
            result = pack["result"]
        else:
            result = self.engine.evaluate(row, recipe)
            if stage != "kl":
                text = result["text"].strip()
                invalid = (
                    result["finish"] != "stop"
                    or not text
                    or "<think>" in text
                    or "</think>" in text
                )
                result.update(
                    task_score=0.0 if invalid else score(row, result["text"]),
                    invalid=invalid,
                )
            save(
                f,
                dict(
                    id=ident,
                    result=result,
                    digest=key(result),
                    frozen=self.freeze,
                    created_ns=time.time_ns(),
                ),
            )
        if recipe:
            n = len(row["prompt_ids"]) if "cont_ids" in row else split_prompt(row)
            check(
                (result["raw"], result["wire"]) == budget(recipe, n), "payload mismatch"
            )
            for ratio in ratios(result["raw"], result["wire"]):
                check(
                    self.p["cr_min"] <= ratio <= self.p["cr_max"], "out-of-band payload"
                )
        self.progress += 1
        return result

    def tasks(self, part, r=None):
        scores = {}
        for task in self.p["max_new_tokens"]:
            selected = [x for x in self.data[part] if x["task"] == task]
            values = []
            bad = 0
            for row in selected:
                result = self.once(part, row, r)
                bad += int(result["invalid"])
                values.append(result["task_score"])
            scores[task] = dict(
                score=mean(values),
                n=len(values),
                bad=bad,
                per_item=values,
                ids=[row["id"] for row in selected],
            )
            if not r:
                check(
                    bad / len(values) <= self.p["max_bad_fraction"]
                    and mean(values) >= self.p["raw_min_score"],
                    f"Raw {part}/{task}: score={mean(values):.4f}, invalid={bad}/{len(values)}. Check chat template, stop IDs, context and token limits.",
                )
        return scores

    def smoke(self):
        self.stage("raw_sanity")
        raw = []
        # Rebuild references on every restart, never unpickle old workdirs.
        for s in self.slices:
            self.engine.evaluate(s, build=True)
            raw.append(self.engine.evaluate(s)["kl"])
        check(
            max(raw) <= self.p["max_self_kl"]
            and min(raw) >= 0
            and all(math.isfinite(x) for x in raw),
            "Raw KL drift",
        )
        probe = self.pool[0][0]
        probe_row = self.engine.evaluate(self.slices[0], probe)
        check(
            math.isfinite(probe_row["kl"])
            and probe_row["kl"] >= self.p["min_probe_kl"],
            "codec probe inactive",
        )
        smoke = dict(raw_kl=raw, probe=probe, probe_result=probe_row)
        save(self.out / "smoke.json", smoke)
        return smoke

    def screen(self, recipes, stage, slices):
        for r in recipes:
            cid = key(r)[:16]
            row = self.table.setdefault(cid, dict(id=cid, recipe=r))
            metrics = [self.once("kl", s, r) for s in slices]
            cr = [v for m in metrics for v in m["ratios"]]
            row[stage] = dict(
                **reduce_kl(metrics), cr_min=min(cr), cr_max=max(cr), n=len(metrics)
            )
            save(self.out / "leaderboard.json", list(self.table.values()))

    def run(self, only_smoke=False, full_check=False):
        self.smoke()
        if only_smoke or full_check:
            for task in self.p["max_new_tokens"]:
                row = next(x for x in self.data["dev"] if x["task"] == task)
                for recipe in (None, self.pool[0][0]):
                    response = self.engine.evaluate(row, recipe)
                    if task == "humaneval":
                        response["smoke_pass"] = (
                            score(row, response["text"])
                            if response["finish"] == "stop"
                            else 0.0
                        )
                    save(
                        self.out
                        / (
                            "smoke_" + task + ("_codec" if recipe else "_raw") + ".json"
                        ),
                        response,
                    )
                    if not recipe:
                        check(
                            response["finish"] == "stop"
                            and bool(response["text"].strip())
                            and "<think>" not in response["text"]
                            and "</think>" not in response["text"],
                            "Raw generation did not finish cleanly",
                        )
        if only_smoke:
            return dict(status="SMOKE_OK", quality_accepted=False)
        raw_dev = self.tasks("dev")
        save(self.out / "raw_dev.json", raw_dev)
        first = initial(self.pool, self.p["seeds"])
        quick = [self.slices[i] for i in (0, 4, 7)]
        self.screen(first, "quick", quick)

        def ranked(stage):
            return sorted(
                (x for x in self.table.values() if stage in x),
                key=lambda x: (x[stage]["rank_loss"], x["id"]),
            )

        new = refine(
            self.pool, [x["recipe"] for x in ranked("quick")], self.p["neighbors"]
        )
        self.screen(new, "quick", quick)
        shortlist = ranked("quick")[: max(6, 2 * self.p["finalists"])]
        self.screen([x["recipe"] for x in shortlist], "full", self.slices)
        dev = []
        for x in ranked("full")[: self.p["finalists"]]:
            c = self.tasks("dev", x["recipe"])
            x["dev"] = compare(raw_dev, c, self.p)
            dev.append(x)
            save(self.out / "leaderboard.json", list(self.table.values()))
        # Freeze one winner before unsealing any held-out scores.
        winner = min(
            dev, key=lambda x: (x["dev"]["worst_drop"], x["full"]["rank_loss"], x["id"])
        )
        lock = self.out / "selection.json"
        if lock.exists():
            check(load(lock) == winner, "selection changed across resume")
        else:
            save(lock, winner)
        self.freeze = key(winner)
        precommit = self.out / "holdout_lock.json"
        if not precommit.exists():
            save(precommit, dict(id=self.freeze, created_ns=time.time_ns()))
        check(load(precommit)["id"] == self.freeze, "holdout lock mismatch")
        baseline = self.tasks("test")
        save(self.out / "raw_test.json", baseline)
        candidate = self.tasks("test", winner["recipe"])
        save(self.out / "candidate_test.json", candidate)
        decision = compare(baseline, candidate, self.p)
        observed = []
        for file in self.cache.glob("*.json"):
            item = load(file)
            if item["id"]["candidate"] == winner["id"]:
                obs = item["result"]
                observed.extend(ratios(obs["raw"], obs["wire"]))
        check(
            len(observed)
            == 2 * (len(self.slices) + len(self.data["dev"]) + len(self.data["test"])),
            "missing winner cases",
        )
        return dict(
            status="PASS" if decision["passed"] else "NO_MATCH",
            quality_accepted=decision["passed"],
            selected=winner,
            comparison=decision,
            cr_min=min(observed),
            cr_max=max(observed),
            evaluated=len(self.table),
            unique_cases=len(list(self.cache.glob("*.json"))),
            completed_cases=self.progress,
        )
