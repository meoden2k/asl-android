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
    split_signatures = {}
    development_pool = test_pool = None
    for path in paths:
        directory = Path(path)
        config = json.loads((directory / "config.json").read_text())
        report = json.loads((directory / "validation.json").read_text())
        splits = config["splits"]
        if not isinstance(splits, dict) or set(splits) != {"train", "val", "test"}:
            raise ValueError("Run config must record train, val and test signer lists")
        if any(not isinstance(ids, list) or
               any(not isinstance(s, str) or not s.strip() for s in ids) for ids in splits.values()):
            raise ValueError("Each split must be a list of signer IDs")
        signature = tuple(tuple(sorted(splits[name])) for name in ("train", "val", "test"))
        if any(not ids or len(ids) != len(set(ids)) for ids in signature):
            raise ValueError("Signer lists must be nonempty and contain no duplicates")
        if any(set(signature[i]) & set(signature[j]) for i in range(3) for j in range(i)):
            raise ValueError("Run config contains overlapping signer splits")
        development = set(splits["train"]) | set(splits["val"])
        test = set(splits["test"])
        if development_pool is None:
            development_pool, test_pool = development, test
        elif development_pool != development or test_pool != test:
            raise ValueError("Cannot aggregate runs with different development/test signer pools")
        key = (config["kind"], config["features"], signature[1])
        if key in split_signatures and split_signatures[key] != signature:
            raise ValueError("Cannot mix runs with different train/val/test splits")
        split_signatures[key] = signature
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
               "unexpected_seeds": sorted(set(reports) - {42, 43, 44}),
               "metrics_across_seeds": metrics}
        folds.append(row)
        configurations.setdefault((kind, features), []).append(row)
    return {"folds": folds, "configurations": [
        {"kind": kind, "features": features, "folds_present": len(rows),
         "expected_folds": 3,
         "complete": (len(rows) == 3 and
                      all(not r["missing_expected_seeds"] and not r["unexpected_seeds"] for r in rows) and
                      set().union(*(set(r["held_out_signers"]) for r in rows)) == development_pool and
                      sum(len(r["held_out_signers"]) for r in rows) == len(development_pool)),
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
