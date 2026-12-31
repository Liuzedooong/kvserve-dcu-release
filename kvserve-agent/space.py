"""Deterministic, budget-constrained initial design and quality-driven refinement."""

import hashlib
import itertools
import json

from hook.kvs_wire import KINDS, budget, ratios


def key(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def limits(r, lengths):
    vals = [v for n in lengths for v in ratios(*budget(r, n))]
    return min(vals), max(vals)


def candidates(policy, lengths):
    pool = []
    for sk, sv, fk, fv, dsa, axis, family in itertools.product(
        range(0, 6),
        range(0, 6),
        range(0, 5),
        range(0, 5),
        (2, 3, 4),
        ("row", "channel"),
        ("binary", "ternary"),
    ):
        if family == "ternary" and (max(sk, sv) > 4 or not any((sk, sv, fk, fv))):
            continue
        r = dict(
            zip(KINDS, (sk, sv, fk, fv, dsa)),
            v_axis=axis,
            family=family,
            order="mask",
            gain=1.0,
        )
        lo, hi = limits(r, lengths)
        if policy["cr_min"] <= lo <= hi <= policy["cr_max"]:
            pool.append((r, lo, hi))
    return pool


def initial(pool, count):
    # Spread across the attainable CR range. Alternate K protection, V axis,
    # and DSA precision. No learned performance claims enter this design.
    selected = []
    for i in range(count):
        target = (4.6, 5.0, 5.35, 5.7)[i % 4]

        def distance(row, i=i, target=target):
            r, a, b = row
            kgoal = (3, 1, 0)[(i // 4) % 3]
            return (
                abs(0.5 * (a + b) - target)
                + 0.35 * (r["family"] != ("ternary" if i % 3 != 1 else "binary"))
                + 0.09 * abs(r["full_k"] - kgoal)
                + 0.07 * abs(r["dsa"] - (4, 3, 2)[i % 3])
                + 0.12 * (r["v_axis"] != ("channel", "row")[i % 2])
                + 0.025 * abs(r["swa_k"] - r["swa_v"]),
                key(r),
            )

        options = [x for x in pool if x[0] not in selected]
        if not options:
            break
        selected.append(min(options, key=distance)[0])
    return selected


def refine(pool, ranked, count):
    result = []
    seen = {key(r) for r in ranked}
    for base in ranked[: max(3, (count + 1) // 2)]:
        around = sorted(
            pool,
            key=lambda p: (
                sum(abs(base[k] - p[0][k]) for k in KINDS)
                + int(base["v_axis"] != p[0]["v_axis"]),
                key(p[0]),
            ),
        )
        variants = [dict(base, gain=0.87), dict(base, order="rotate")] + [
            p[0] for p in around
        ]
        for r in variants:
            if len(result) >= count:
                break
            if key(r) not in seen:
                if r["order"] == "rotate" and all(r[k] % 4 == 0 for k in KINDS[:-1]):
                    continue
                result.append(r)
                seen.add(key(r))
                if len(result) % 2 == 0:
                    break
    return result
