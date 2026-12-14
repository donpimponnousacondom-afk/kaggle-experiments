"""Compare every headline number with its underlying fine-grained records."""

import csv
import json
from collections import Counter
from xml.etree import ElementTree

import pytest

from qwen4.scripts.analysis import DATA, ROOT, compare, gain, rows, summary


def test_speed_campaign():
    report = summary()
    assert report["study"] == dict(
        workers_or_runs=27,
        warmups_removed=25,
        outputs=902,
        usable_before_pairing=848,
        tokens=1_518_724,
    )
    expected = {
        "q6_ram": (52.01, 72.01, 6, 6, 6),
        "q6_relaxed": (69.52, 86.88, 6, 6, 0),
        "q6_four_experts": (65.27, 117.30, 4, 4, 0),
        "iq3_standard": (48.48, 59.03, 30, 29, 0),
        "iq3_small_table": (49.31, 78.66, 6, 6, 0),
        "iq3_four_experts": (45.24, 112.90, 4, 4, 0),
    }
    for key, (a, b, n, wins, identical) in expected.items():
        row = report["comparisons"][key]
        assert round(row["base_tps"], 2) == a
        assert round(row["candidate_tps"], 2) == b
        assert (row["pairs"], row["faster"], row["identical"]) == (n, wins, identical)


def test_controlled_memory_change():
    paired = compare(rows("speed-steps"), ["ram-q6"])
    metrics = paired.summary()
    assert metrics["tokens_per_arm"] == 8960
    assert round(metrics["base_wall_tps"], 2) == 48.68
    assert round(metrics["candidate_wall_tps"], 2) == 68.60
    assert round(metrics["gain_pct"], 1) == 38.4
    assert round(gain(metrics["base_mhz"], metrics["candidate_mhz"]), 1) == 17.1
    for a, b in zip(paired.before, paired.after, strict=True):
        config_a, config_b = map(json.loads, (a["config"], b["config"]))
        assert config_b == dict(config_a, host_eager=True)
        for k in ("library", "plugin", "digest", "tokens", "seed", "ctx", "prompt_sha"):
            assert a[k] == b[k]
        assert int(a["server_read_bytes"]) > 0
        assert int(b["server_read_bytes"]) == 0
    pairs = [r for r in rows("speed-standard") if r["run"] == "ram-q6"]
    assert Counter(r["order"] for r in pairs) == {"AB": 3, "BA": 3}
    for key, source in (("base_tps", "base_s"), ("candidate_tps", "standard_s")):
        assert 8960 / sum(float(r[source]) for r in pairs) == pytest.approx(
            metrics[key], abs=0.0001
        )


def test_pairing_fails_on_mismatch():
    pair = compare(rows("speed-steps"), ["ram-q6"])
    pair.after[1]["seed"] = "0"
    with pytest.raises(ValueError, match="seed"):
        pair.summary()


def test_server_versus_component():
    p = summary()["anchor"]
    assert p["questions"] == p["unchanged"] == 12
    assert round(p["draft_time_change_pct"], 1) == -8.6
    assert round(p["warm_change_pct"], 1) == 1.1
    assert all(
        r["candidate_set_changes"] == r["greedy_changes"] == "0" for r in rows("draft-parity")
    )


def test_coding_grades_and_budgets():
    tasks = rows("coding-by-problem")
    assert len(tasks) == 120
    assert sum(int(x["completion_tokens"]) for x in tasks) == 2_076_823
    problems = {(r["problem"], r["seed"]) for r in tasks}
    assert len(problems) == 20
    for run in rows("coding-runs"):
        group = [r for r in tasks if r["label"] == run["label"]]
        assert len(group) == 20 == int(run["attempts"])
        assert {(r["problem"], r["seed"]) for r in group} == problems
        tokens = sum(int(r["completion_tokens"]) for r in group)
        elapsed = sum(int(r["completion_tokens"]) / float(r["decode_tps"]) for r in group)
        assert tokens == int(run["generated_tokens"])
        assert round(tokens / elapsed, 3) == float(run["aggregate_decode_tps"])
        assert sum(r["passed"] == "True" for r in group) == int(run["passed"])
        assert sum(r["finish"] == "length" for r in group) == int(run["hit_output_cap"])
        assert sum(int(r["output_budget"]) == 49152 for r in group) == int(run["budget_49152"])
        assert all(r["passed"] == "False" for r in group if r["finish"] == "length")
    capped = {
        (r["problem"], r["seed"])
        for r in tasks
        if r["label"] == "DFlash2 tuned" and r["finish"] == "length"
    }
    retry = rows("coding-retries")
    assert len(retry) == 5 and sum(r["passed"] == "True" for r in retry) == 2
    assert {(r["problem"], r["seed"]) for r in retry} == capped
    assert {r["output_cap"] for r in retry} == {"98304"}


def test_long_context_warning():
    wide = rows("wide-attempts")
    assert len(wide) == 15
    ram = [r for r in wide if r["policy"] == "RAM"]
    assert len(ram) == 7 and all(r["outcome"] == "CUDA out of memory" for r in ram)
    assert sum(r["outcome"] == "output" for r in wide) == 4
    lookup = next(r for r in rows("context-turns") if r["prompt_tokens"] == "500016")
    assert lookup["context"] == "524288" and lookup["passed"] == "True"
    assert round(float(lookup["first_token_s"]), 1) == 734.8


def test_machine_readable_tables():
    catalogue = (DATA / "README.md").read_text()
    for path in DATA.iterdir():
        if path.suffix == ".json":
            json.loads(path.read_text())
        elif path.suffix == ".csv":
            with path.open(newline="") as stream:
                grid = csv.reader(stream)
                header = next(grid)
                assert len(header) == len(set(header))
                assert all(len(r) == len(header) for r in grid)
        else:
            continue
        assert f"]({path.name})" in catalogue, path.name


def test_graphs_have_accessible_titles():
    figures = ROOT / "figures"
    for src in figures.glob("*.svg"):
        el = ElementTree.parse(src).getroot()
        for tag in ("title", "desc"):
            assert el.find("{http://www.w3.org/2000/svg}" + tag).text
        assert src.with_suffix(".png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
