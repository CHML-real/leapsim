"""Run E1–E6 with fixed seeds and write standard JSON to the requested directory."""

import argparse
import json
import math
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

from leapsim import experiments as ex
from leapsim.claims import evaluate_claims


def json_value(value):
    """Represent an undefined statistic or missing threshold as JSON null."""
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=5, help="number of seeds, starting at zero")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be at least 1")

    seeds = range(args.seeds)
    experiments = [
        ("E1", ex.e1_leap),
        ("E2", ex.e2_error_sources),
        ("E3", partial(ex.e3_boundaries, alphas=(0.4, 0.5, 0.6))),
        ("E4", ex.e4_dual_ensemble),
        ("E5", ex.e5_growth),
        ("E6", ex.e6_ontology),
        ("E6b", ex.e6b_twins),
    ]
    results, start = {}, time.monotonic()
    for name, run in experiments:
        results[name] = run(seeds=seeds)
        print(f"{name} done {time.monotonic() - start:.1f}s", flush=True)

    packages = ("numpy", "scipy", "epistemic-space", "epistemic-gate", "mapie", "duens", "kledger")
    results["claims"] = evaluate_claims(json_value(results))
    results["config"] = {
        "schema_version": 2,
        "seeds": list(seeds),
        "world": {"k": 24, "m": 16, "signal": 2.5, "known_frac": 0.5},
        "versions": {package: version(package) for package in packages},
    }
    data = json.dumps(json_value(results), indent=1, allow_nan=False) + "\n"
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "results.json"
    path.write_text(data, encoding="utf-8")
    print("saved", path)


if __name__ == "__main__":
    main()
