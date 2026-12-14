"""Recalculate the headline comparisons from individual timed outputs."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
IQ3_REPEATS = ("retest-iq3", "locked-iq3", "preload-iq3", "edge-iq3", "memory-iq3")


def rows(stem):
    with (DATA / f"{stem}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def rate(items, time_field="seconds"):
    """Throughput measured over total decode (or total request) duration."""
    return sum(int(r["tokens"]) for r in items) / sum(float(r[time_field]) for r in items)


def gain(before, after):
    return 100 * (after / before - 1)


def clock(row):
    return mean(float(row[f"gpu{i}_mean_mhz"]) for i in (0, 1))


@dataclass
class Comparison:
    before: list
    after: list

    def summary(self):
        a, b = self.before, self.after
        pairs = list(zip(a, b, strict=True))
        for x, y in pairs:
            require(x["usable"] == y["usable"] == "True", "Failed quick check in comparison")
            for key in ["run", "problem", "seed", "tokens", "prompt_sha", "limit"]:
                require(x[key] and x[key] == y[key], f"{key} mismatch in {x['run']}")
            require(len(x["digest"]) == len(y["digest"]) == 64, "Missing response hash")
        return {
            "pairs": len(pairs),
            "different_tasks": len({x["problem"] for x in a}),
            "tokens_per_arm": sum(int(x["tokens"]) for x in a),
            "base_tps": rate(a),
            "candidate_tps": rate(b),
            "gain_pct": gain(rate(a), rate(b)),
            "base_wall_tps": rate(a, "elapsed"),
            "candidate_wall_tps": rate(b, "elapsed"),
            "wall_gain_pct": gain(rate(a, "elapsed"), rate(b, "elapsed")),
            "faster": sum(float(x["seconds"]) > float(y["seconds"]) for x, y in pairs),
            "identical": sum(x["digest"] == y["digest"] for x, y in pairs),
            "base_mhz": mean(map(clock, a)),
            "candidate_mhz": mean(map(clock, b)),
        }


def compare(timed, runs, arm="B", reasoning_only=False):
    """Match within each worker, task type and pair number, independent of order."""

    def side(letter):
        found = {}
        for row in timed:
            if row["run"] not in runs or row["arm"] != letter:
                continue
            if row["stage"] not in {"writing", "confirmation", "bridge"}:
                continue
            writing = row["stage"] == "writing"
            if reasoning_only and writing:
                continue
            key = row["run"], writing, int(row["pair"])
            require(key not in found, f"Duplicate pair {key}")
            found[key] = row
        return found

    left, right = side("A"), side(arm)
    require(left and left.keys() == right.keys(), f"Unmatched rows for {runs}")
    return Comparison([left[k] for k in sorted(left)], [right[k] for k in sorted(left)])


def comparisons(timed):
    return {
        "q6_ram": compare(timed, ["ram-q6"]),
        "q6_relaxed": compare(timed, ["confirm-q6"]),
        "q6_four_experts": compare(timed, ["repacked-q6"], reasoning_only=True),
        "iq3_standard": compare(timed, IQ3_REPEATS, arm="C"),
        "iq3_small_table": compare(timed, ["preload-iq3"]),
        "iq3_four_experts": compare(timed, ["edge-iq3"], reasoning_only=True),
    }


def warm_patch():
    report = json.loads((DATA / "paired-speed.json").read_text())["patch"]
    # ABBA. The first unpatched pass ran cold. Keep the final two passes separate.
    _, _, patched, baseline = report["ordered_aggregate_tps"]
    point = next(
        row
        for row in rows("draft-timing")
        if row["sequences"] == "1" and row["draft_depth"] == "3"
    )
    return {
        "warm_base_tps": baseline,
        "warm_patched_tps": patched,
        "warm_change_pct": gain(baseline, patched),
        "unchanged": report["control_vs_candidate_matches"],
        "questions": report["n_questions"],
        "base_draft_ms": float(point["control_ms"]),
        "patched_draft_ms": float(point["patched_ms"]),
        "draft_time_change_pct": float(point["time_change_pct"]),
    }


def summary():
    steps = rows("speed-steps")
    timed = [r for r in steps if r["stage"] != "warmup"]
    return {
        "study": {
            "workers_or_runs": len({r["run"] for r in timed}),
            "warmups_removed": len(steps) - len(timed),
            "outputs": len(timed),
            "usable_before_pairing": sum(r["usable"] == "True" for r in timed),
            "tokens": sum(int(r["tokens"]) for r in timed),
        },
        "comparisons": {key: pair.summary() for key, pair in comparisons(timed).items()},
        "anchor": warm_patch(),
    }


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
