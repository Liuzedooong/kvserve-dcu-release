"""Produce a frozen workload from local, user-supplied records."""

import collections
import difflib
import gzip
import json
import random
import re
import string
from pathlib import Path

from hook.kvs_wire import check

TASKS = ("openmrcr", "hotpotqa", "humaneval")
METRICS = {
    "hotpotqa": "token F1",
    "openmrcr": "prefix + similarity",
    "humaneval": "HumanEval + Python context, pass@1",
}


def select(policy, dataset):
    tasks = [x.strip().lower() for x in dataset.split(",")]
    check(
        set(tasks) <= set(TASKS) and len(tasks) == len(set(tasks)),
        "choose hotpotqa, humaneval, openmrcr or a comma-separated subset",
    )
    return dict(policy, max_new_tokens={k: policy["max_new_tokens"][k] for k in tasks})


def dataset_file(folder, task):
    names = [task] if task != "humaneval" else ["humaneval", "HumanEval"]
    options = [
        folder / (name + ext) for name in names for ext in (".jsonl", ".jsonl.gz")
    ]
    found = [p for p in folder.iterdir() if p in options and p.is_file()]
    check(
        len(found) == 1,
        f"expected one {task} JSONL or JSONL.gz in STEP5_DATA, found {len(found)}",
    )
    return found[0]


def code_context(tok):
    # Fixed in-repository Python text. No solutions, tests or other task rows.
    root = Path(__file__).resolve().parent
    text = "\n\n".join(
        (root / name).read_text()
        for name in ("hook/kvs_wire.py", "space.py", "backend.py", "hook/hook_impl.py")
    )
    ids = tok.encode(text, add_special_tokens=False)
    check(len(ids) >= 4608, "insufficient Python context")
    return tok.decode(ids[:4608], skip_special_tokens=False)


def normalized(text):
    s = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split()


def score(row, text):
    if row["task"] == "humaneval":
        import code_eval

        return code_eval.run_program(code_eval.program(row, text))
    text = text.strip()
    if row["task"] == "openmrcr":
        prefix = row["prefix"]
        if not text.startswith(prefix):
            return 0.0
        g = row["gold"]
        if g.startswith(prefix):
            g = g[len(prefix) :]
        return difflib.SequenceMatcher(
            None, g.strip(), text[len(prefix) :].strip(), autojunk=False
        ).ratio()
    tokens = normalized(text)

    def f1(g):
        truth = normalized(g)
        n = sum((collections.Counter(tokens) & collections.Counter(truth)).values())
        return 2 * n / max(1, len(tokens) + len(truth))

    return max(f1(g) for g in row["answers"])


def render(tok, messages):
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if text.rstrip().endswith("<think>"):
        text = text.rstrip() + "\n</think>\n"
    return tok.encode(text, add_special_tokens=False)


def prepare(tok, folder, per_task, dev, tasks=("hotpotqa",)):
    rng = random.Random(20261227)
    groups = {"dev": [], "test": []}
    seen = set()
    for task in tasks:
        fn = dataset_file(folder, task)
        ctx = code_context(tok) if task == "humaneval" else None
        task_ids = set()
        rows = []
        with (gzip.open if fn.suffix == ".gz" else open)(
            fn, "rt", encoding="utf8"
        ) as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                x = json.loads(line)
                row = dict(id=f"{task}-{lineno}", task=task)
                if task == "openmrcr":
                    msgs = x["prompt"]
                    if isinstance(msgs, str):
                        msgs = json.loads(msgs)
                    g = x.get("answer", x.get("gold"))
                    prefix = x.get("random_string_to_prepend", x.get("prefix"))
                    check(
                        isinstance(g, str)
                        and g.strip()
                        and isinstance(prefix, str)
                        and prefix.strip(),
                        f"missing MRCR gold or prefix at {lineno}",
                    )
                    row.update(gold=g, prefix=prefix)
                elif task == "humaneval":
                    fields = ("task_id", "prompt", "entry_point", "test")
                    check(
                        all(isinstance(x.get(k), str) and x[k].strip() for k in fields)
                        and x["entry_point"].isidentifier()
                        and re.search(r"^def\s+check\s*\(", x["test"], re.M),
                        f"bad HumanEval record at {lineno}",
                    )
                    if x["task_id"] in task_ids:
                        continue
                    task_ids.add(x["task_id"])
                    row.update({k: x[k] for k in fields})
                    msgs = [
                        dict(
                            role="user",
                            content=(
                                "Python task "
                                + row["task_id"]
                                + ". Reference code follows.\n"
                                + ctx
                                + "\nEnd of reference. Solve the independent task below. Return only a complete Python function with any required imports.\n"
                                + row["prompt"]
                            ),
                        )
                    ]
                else:
                    msgs = [
                        dict(
                            role="user",
                            content="Answer with only the short answer, without reasoning.\n\n"
                            + x["context"]
                            + "\n\nQuestion: "
                            + x["input"]
                            + "\nShort answer:",
                        )
                    ]
                    check(
                        isinstance(x["answers"], list)
                        and any(normalized(g) for g in x["answers"]),
                        "bad answers",
                    )
                    row.update(answers=x["answers"])
                ids = render(tok, msgs)
                if not 4608 <= len(ids) <= 30720:
                    continue
                sig = row["prompt"] if task == "humaneval" else tuple(ids)
                if sig in seen:
                    continue
                seen.add(sig)
                rows.append(dict(row, prompt_ids=ids))
                if len(rows) == dev + per_task:
                    break
        check(
            len(rows) == dev + per_task,
            f"{task}: need {dev + per_task} unique 4608..30720 token prompts, found {len(rows)}",
        )
        rng.shuffle(rows)
        groups["dev"] += rows[:dev]
        groups["test"] += rows[dev:]
    # Four dev contexts and four independent synthetic passkey continuations.
    slices = []
    for j, t in enumerate(groups["dev"][:4]):
        ids = t["prompt_ids"]
        n = min((len(ids) - 256) // 64 * 64, 11008 if j else 4096)
        if t["task"] == "humaneval":
            n = (len(ids) - 64) // 64 * 64
        slices.append(
            dict(
                id=f"doc{j}",
                prompt_ids=ids[:n],
                cont_ids=ids[n : n + 256],
                is_retrieval=False,
            )
        )

    def enc(s):
        return tok.encode(s, add_special_tokens=False)

    fill = enc(" The monthly log records inspections of bridges and railways. ")
    for j, n in enumerate([16384, 16384, 30656, 30656]):
        key = str(rng.randrange(10000000, 99999999))
        needle = enc(" The secret archive code is " + key + ". ")
        question = enc("\nWhat is the secret archive code?\nAnswer:")
        seq = (fill * (n // len(fill) + 1))[: n - len(needle) - len(question)]
        i = int(len(seq) * (0.85 if j % 2 else 0.15))
        prompt = seq[:i] + needle + seq[i:] + question
        cont = enc(
            " The code is "
            + key
            + ". The archive code is "
            + key
            + ". This is the exact number recorded."
        )
        # Keep the continuation in the vendor prefill path. Score only
        # predictions before the padding, starting with the first answer token.
        end = len(cont) - 1
        pad = enc(" Confirmed.")
        check(pad and end >= 1, "empty retrieval continuation")
        cont += (pad * 64)[: max(0, 64 - len(cont))]
        slices.append(
            dict(
                id=f"ret{j}",
                prompt_ids=prompt,
                cont_ids=cont,
                is_retrieval=True,
                ans_start=max(0, len(enc(" The code is")) - 1),
                ans_end=end,
            )
        )
    return dict(slices=slices, **groups)


def split_prompt(row):
    # Strictly shorter aligned Phase A. Phase B has 64..127 suffix tokens.
    if row["task"] == "humaneval":
        return (len(row["prompt_ids"]) - 1) // 64 * 64
    return (len(row["prompt_ids"]) // 64 - 1) * 64


def validate(data, policy):
    ids = set()
    prompts = set()
    for group in ("dev", "test"):
        rows = data[group]
        for task in policy["max_new_tokens"]:
            check(
                sum(r["task"] == task for r in rows) >= (4 if group == "dev" else 12),
                f"too few {group} {task}",
            )
        for r in rows:
            p = r["prompt_ids"]
            check(
                r["task"] in policy["max_new_tokens"]
                and 4608 <= len(p) <= 30720
                and len(p) + policy["max_new_tokens"][r["task"]] <= 32768,
                "task length",
            )
            check(tuple(p) not in prompts, "repeated task")
            prompts.add(tuple(p))
    ss = data["slices"]
    check(
        len(ss) == 8 and sum(bool(s["is_retrieval"]) for s in ss) == 4,
        "expected four text and four retrieval slices",
    )
    for s in ss:
        n = len(s["prompt_ids"])
        check(
            n >= 4096
            and n % 64 == 0
            and 2 <= len(s["cont_ids"]) <= 256
            and n + len(s["cont_ids"]) <= 32768,
            "slice length",
        )
        check(
            not any(
                tuple(s["prompt_ids"]) == tuple(r["prompt_ids"][:n])
                for r in data["test"]
            ),
            "holdout leak",
        )
    for r in ss + data["dev"] + data["test"]:
        check(
            re.fullmatch(r"[a-zA-Z0-9_-]+", r["id"]) and r["id"] not in ids,
            "invalid or duplicate ID",
        )
        ids.add(r["id"])
        check(
            all(
                type(x) is int and x >= 0
                for x in r["prompt_ids"] + r.get("cont_ids", [])
            ),
            "bad token",
        )
    return sorted(
        {len(s["prompt_ids"]) for s in ss}
        | {split_prompt(r) for r in data["dev"] + data["test"]}
    )
