"""Aggregate development reports by configuration and held-out signer group.

Fold variation and seed variation are reported separately; these are descriptive
statistics, not an independent-sample confidence interval.
"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

METRICS = ["classifier_macro_f1_detected_only", "known_accuracy_with_rejection",
           "known_coverage", "unsupported_gesture_false_accept_rate"]


def stats(values):
    return {"n": len(values), "mean": mean(values) if values else None,
            "std": stdev(values) if len(values) > 1 else None}


def aggregate(paths):
    groups = {}
    for path in paths:
        directory = Path(path)
        config = json.loads((directory / "config.json").read_text())
        report = json.loads((directory / "validation.json").read_text())
        key = (config["kind"], config["features"], tuple(sorted(config["splits"]["val"])))
        seed = config["seed"]
        group = groups.setdefault(key, {})
        if seed in group:
            raise ValueError(f"Duplicate run for {key}, seed {seed}")
        group[seed] = report
    folds = []
    configurations = {}
    for (kind, features, signers), reports in sorted(groups.items()):
        metrics = {m: stats([r[m] for r in reports.values() if r.get(m) is not None]) for m in METRICS}
        row = {"kind": kind, "features": features, "held_out_signers": signers,
               "seeds": sorted(reports), "missing_expected_seeds": sorted({42, 43, 44} - set(reports)),
               "metrics_across_seeds": metrics}
        folds.append(row)
        configurations.setdefault((kind, features), []).append(row)
    return {"folds": folds, "configurations": [
        {"kind": kind, "features": features, "folds_present": len(rows),
         "metrics_across_fold_means": {m: stats([r["metrics_across_seeds"][m]["mean"]
             for r in rows if r["metrics_across_seeds"][m]["mean"] is not None]) for m in METRICS}}
        for (kind, features), rows in sorted(configurations.items())],
        "interpretation": "Development/model-selection scores; folds overlap in training data. Not an unbiased test estimate or confidence interval."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="Run directories containing config.json and validation.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).write_text(json.dumps(aggregate(args.runs), indent=2))
