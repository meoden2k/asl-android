"""Train or evaluate isolated ASL handshape classifiers; see docs/roadmap.md.

One JSONL record per independent trial, with landmarks at a fixed capture time.
No accuracy or Android performance claims are made by this starter script.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

LABELS = list("ABCDFILOVY")
NEGATIVES = {"__unknown__", "__no_hand__"}


def feature(row, normalized=True):
    w, h = float(row["width"]), float(row["height"])
    if not np.isfinite([w, h]).all() or min(w, h) <= 0:
        raise ValueError("Image dimensions must be finite and positive")
    points = row.get("landmarks")
    if points is None:
        return None
    p = np.asarray(points, dtype=np.float32)
    if p.shape != (21, 3) or not np.isfinite(p).all():
        raise ValueError("Expected finite landmarks with shape [21,3]")
    # Same pixel scale on all axes. Keep orientation information.
    p = p * np.asarray([1., h / w, 1.], dtype=np.float32)
    centered = p - p[0]
    scale = float(np.linalg.norm(centered[9]))
    # Reject the same unusable trials in raw and normalized baselines.
    if scale < 1e-6:
        return None
    if normalized:
        p = centered / scale
    return p.reshape(63).astype(np.float32)


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [r["trial_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("trial_id must be globally unique: one record per trial")
    for row in rows:
        if row["label"] not in set(LABELS) | NEGATIVES:
            raise ValueError(f"Unsupported label: {row['label']}")
        for key in ("signer_id", "session_id", "trial_id"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing {key}")
        if "landmarks" not in row:
            raise ValueError("landmarks must be explicit; use null for detection failure")
        if not isinstance(row.get("condition"), str) or not row["condition"].strip():
            raise ValueError("Every trial needs a condition for the evaluation breakdown")
        feature(row)
    return rows


def validate_splits(splits):
    names = ("train", "val", "test")
    if not isinstance(splits, dict) or set(splits) != set(names):
        raise ValueError("Split file must contain exactly train, val and test")
    groups = []
    for name in names:
        signers = splits[name]
        if (not isinstance(signers, list) or not signers or
                any(not isinstance(s, str) or not s.strip() for s in signers)):
            raise ValueError("Each split must be a nonempty list of signer IDs")
        if len(set(signers)) != len(signers):
            raise ValueError("Duplicate signer ID in split")
        groups.append(set(signers))
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError("Signer lists must be disjoint")
    return groups


def classifier_data(rows, normalized):
    pairs = [(feature(r, normalized), LABELS.index(r["label"]))
             for r in rows if r["label"] in LABELS]
    pairs = [(x, y) for x, y in pairs if x is not None]
    if not pairs:
        raise ValueError("No detected, supported trials in this split")
    x, y = zip(*pairs)
    if set(y) != set(range(len(LABELS))):
        raise ValueError("Every split must contain all ten classes with detected hands")
    return np.stack(x), np.asarray(y, dtype=np.int32)


def trial_probabilities(rows, predictor, normalized):
    features = [feature(r, normalized) for r in rows]
    indices = [i for i, x in enumerate(features) if x is not None]
    probabilities = np.zeros((len(rows), len(LABELS)), dtype=np.float32)
    if indices:
        predicted = np.asarray(predictor(np.stack([features[i] for i in indices])), dtype=np.float32)
        if predicted.shape != (len(indices), len(LABELS)):
            raise ValueError("Predictor must return one row of ten scores per detected trial")
        if not np.isfinite(predicted).all():
            raise ValueError("Predictor returned non-finite scores")
        if ((predicted < 0).any() or (predicted > 1).any() or
                not np.allclose(predicted.sum(axis=1), 1., atol=.02, rtol=0)):
            raise ValueError("Predictor must return softmax scores, not logits")
        probabilities[indices] = predicted
    return probabilities, np.asarray([x is not None for x in features])


def summarize(rows, probabilities, detected, threshold):
    if not rows:
        raise ValueError("Cannot evaluate an empty partition")
    if not np.isfinite(threshold) or not 0. <= threshold <= 1.:
        raise ValueError("Threshold must be finite and between zero and one")
    known = np.asarray([r["label"] in LABELS for r in rows])
    truth = np.asarray([LABELS.index(r["label"]) if r["label"] in LABELS else -1 for r in rows])
    predicted = np.argmax(probabilities, axis=1)
    accepted = detected & (probabilities.max(axis=1) >= threshold)
    correct = accepted & (predicted == truth) & known
    offline = known & detected
    selective = known & accepted
    unknown_gesture = np.asarray([r["label"] == "__unknown__" for r in rows])
    no_hand = np.asarray([r["label"] == "__no_hand__" for r in rows])
    landmarks_present = np.asarray([r.get("landmarks") is not None for r in rows])
    rejected_predictions = np.where(accepted, predicted, len(LABELS))
    matrix = np.zeros((len(LABELS), len(LABELS) + 1), dtype=np.int64)
    if known.any():
        matrix = confusion_matrix(truth[known], rejected_predictions[known],
            labels=list(range(len(LABELS) + 1)))[:len(LABELS), :]
    def rate(num, den):
        return float(num / den) if den else None
    return {
        "trials": len(rows), "known_trials": int(known.sum()),
        "known_landmark_presence_rate": rate((known & landmarks_present).sum(), known.sum()),
        "known_valid_feature_rate": rate((known & detected).sum(), known.sum()),
        "known_accuracy_with_rejection": rate(correct.sum(), known.sum()),
        "known_coverage": rate(selective.sum(), known.sum()),
        "known_selective_accuracy": rate(correct.sum(), selective.sum()),
        "negative_false_accept_rate": rate((~known & accepted).sum(), (~known).sum()),
        "unsupported_gesture_false_accept_rate": rate((unknown_gesture & accepted).sum(), unknown_gesture.sum()),
        "no_hand_false_accept_rate": rate((no_hand & accepted).sum(), no_hand.sum()),
        "classifier_macro_f1_detected_only": float(f1_score(
            truth[offline], predicted[offline], labels=list(range(len(LABELS))),
            average="macro", zero_division=0)) if offline.any() else None,
        "classifier_class_support_detected_only": {
            label: int((offline & (truth == i)).sum()) for i, label in enumerate(LABELS)},
        "classifier_macro_f1_label_count": len(LABELS),
        "confusion_row_labels": LABELS,
        "confusion_column_labels": LABELS + ["__reject__"],
        "known_confusion_with_reject_column": matrix.tolist(),
    }


def choose_threshold(rows, probabilities, detected):
    if not any(r["label"] in LABELS for r in rows):
        raise ValueError("Calibration needs supported gestures")
    if not any(r["label"] == "__unknown__" for r in rows):
        raise ValueError("Calibration needs unsupported hand gestures")
    candidates = []
    for threshold in np.linspace(0., 1., 101):
        report = summarize(rows, probabilities, detected, float(threshold))
        # No-hand trials are assessed separately and never weight this objective.
        score = (report["known_accuracy_with_rejection"] +
                 1. - report["unsupported_gesture_false_accept_rate"]) / 2.
        candidates.append((score, float(threshold), report))
    _, threshold, report = max(candidates, key=lambda entry: (
        entry[0], entry[2]["known_accuracy_with_rejection"], entry[1]))
    return threshold, report


def grouped_report(rows, probabilities, detected, threshold):
    report = summarize(rows, probabilities, detected, threshold)
    for field in ("signer_id", "condition"):
        report["by_" + field] = {}
        for value in sorted({str(r.get(field, "__missing__")) for r in rows}):
            indices = [i for i, r in enumerate(rows) if str(r.get(field, "__missing__")) == value]
            report["by_" + field][value] = summarize(
                [rows[i] for i in indices], probabilities[indices], detected[indices], threshold)
    return report


def make_predictor(out, tflite_path):
    if tflite_path:
        from ai_edge_litert.interpreter import Interpreter
        interpreter = Interpreter(model_path=tflite_path)
        interpreter.allocate_tensors()
        input_info = interpreter.get_input_details()[0]
        output_info = interpreter.get_output_details()[0]
        if input_info["dtype"] != np.float32 or output_info["dtype"] != np.float32:
            raise ValueError("Evaluator accepts float I/O only; add quant/dequant for INT8 I/O")
        def predictor(batch):
            output = []
            for sample in batch:
                interpreter.set_tensor(input_info["index"], sample[None].astype(np.float32))
                interpreter.invoke()
                output.append(interpreter.get_tensor(output_info["index"])[0])
            return np.stack(output)
        return predictor
    import tensorflow as tf
    model = tf.keras.models.load_model(out / "model.keras")
    return lambda batch: model(batch, training=False).numpy()


def model_digest(out, tflite_path):
    return hashlib.sha256(Path(tflite_path or out / "model.keras").read_bytes()).hexdigest()


def compare_probabilities(reference, candidate, detected, threshold):
    if not detected.any():
        return {"detected_trials": 0, "max_abs_output_difference": None,
                "mean_abs_output_difference": None, "top1_agreement": None,
                "acceptance_agreement": None}
    a, b = reference[detected], candidate[detected]
    return {"detected_trials": int(detected.sum()),
            "max_abs_output_difference": float(np.abs(a - b).max()),
            "mean_abs_output_difference": float(np.abs(a - b).mean()),
            "top1_agreement": float((a.argmax(axis=1) == b.argmax(axis=1)).mean()),
            "acceptance_agreement": float(((a.max(axis=1) >= threshold) ==
                                            (b.max(axis=1) >= threshold)).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "evaluate", "calibrate"])
    parser.add_argument("--data", required=True)
    parser.add_argument("--splits", required=True, help="JSON with train/val/test signer ID lists")
    parser.add_argument("--out", required=True)
    parser.add_argument("--kind", choices=["linear", "mlp"], default="mlp")
    parser.add_argument("--features", choices=["raw", "normalized"], default="normalized")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tflite", help="Evaluate this .tflite file instead of the Keras model")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--compare-keras", action="store_true", help="Compare TFLite with Keras on val only")
    parser.add_argument("--calibration", help="Calibration JSON bound to this model's SHA256")
    parser.add_argument("--report", help="Also write evaluation/calibration report to this JSON path")
    args = parser.parse_args()
    if args.mode == "calibrate" and args.split != "val":
        parser.error("Threshold calibration is allowed on val only")
    if args.compare_keras and (not args.tflite or args.split != "val" or args.mode != "evaluate"):
        parser.error("--compare-keras requires evaluate --tflite ... --split val")
    if args.mode == "calibrate" and not args.report:
        parser.error("calibrate requires --report to save the model-specific threshold")
    if args.mode == "calibrate" and args.calibration:
        parser.error("calibrate cannot consume another calibration file")
    out = Path(args.out)
    splits = json.loads(Path(args.splits).read_text())
    groups = validate_splits(splits)
    rows = load_rows(args.data)
    if {r["signer_id"] for r in rows} - set.union(*groups):
        raise ValueError("Every signer must have an explicit split")
    partition = {k: [r for r in rows if r["signer_id"] in splits[k]] for k in splits}
    if args.mode == "train":
        import tensorflow as tf
        if out.exists():
            raise ValueError("Choose a new output directory to preserve previous experiments")
        tf.keras.utils.set_random_seed(args.seed)
        normalized = args.features == "normalized"
        x, y = classifier_data(partition["train"], normalized)
        xv, yv = classifier_data(partition["val"], normalized)
        if not any(r["label"] == "__unknown__" for r in partition["val"]):
            raise ValueError("Validation needs unsupported hand gestures for threshold selection")
        layers = [tf.keras.layers.Input(shape=(63,), name="features")]
        if args.kind == "mlp":
            layers += [tf.keras.layers.Dense(64, activation="relu"),
                       tf.keras.layers.Dense(32, activation="relu")]
        layers += [tf.keras.layers.Dense(len(LABELS), activation="softmax",
                                        kernel_regularizer=tf.keras.regularizers.l2(1e-4))]
        model = tf.keras.Sequential(layers)
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        history = model.fit(x, y, validation_data=(xv, yv), batch_size=32, epochs=100,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                                        restore_best_weights=True)])
        predictor = lambda batch: model(batch, training=False).numpy()
        p, d = trial_probabilities(partition["val"], predictor, normalized)
        threshold, _ = choose_threshold(partition["val"], p, d)
        report = grouped_report(partition["val"], p, d, threshold)
        out.mkdir(parents=True)
        model.save(out / "model.keras")
        model.export(str(out / "saved_model"))
        converter = tf.lite.TFLiteConverter.from_saved_model(str(out / "saved_model"))
        (out / "model_fp32.tflite").write_bytes(converter.convert())
        config = {"kind": args.kind, "features": args.features, "seed": args.seed,
                  "labels": LABELS, "threshold": threshold, "splits": splits,
                  "threshold_objective": "equal weight known correct rate and unsupported-gesture rejection; excludes no-hand; ties preserve known correct rate"}
        (out / "config.json").write_text(json.dumps(config, indent=2))
        (out / "history.json").write_text(json.dumps(history.history, indent=2))
        (out / "validation.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    else:
        config = json.loads((out / "config.json").read_text())
        if config["splits"] != splits:
            raise ValueError("Evaluation split differs from the recorded training split")
        if config["labels"] != LABELS:
            raise ValueError("Label order differs from the current code")
        predictor = make_predictor(out, args.tflite)
        selected_rows = partition[args.split]
        p, d = trial_probabilities(selected_rows, predictor, config["features"] == "normalized")
        threshold = config["threshold"]
        digest = model_digest(out, args.tflite)
        if args.calibration:
            calibration = json.loads(Path(args.calibration).read_text())
            if calibration["model_sha256"] != digest or calibration["split"] != "val":
                raise ValueError("Calibration does not match this model or was not fitted on val")
            if calibration["splits"] != splits or calibration["labels"] != LABELS:
                raise ValueError("Calibration split/labels differ")
            if calibration["features"] != config["features"]:
                raise ValueError("Calibration preprocessing differs")
            threshold = float(calibration["threshold"])
        if args.mode == "calibrate":
            threshold, _ = choose_threshold(selected_rows, p, d)
        report = grouped_report(selected_rows, p, d, threshold)
        report.update({"split": args.split, "threshold": threshold, "model_sha256": digest,
                       "splits": splits, "labels": LABELS, "features": config["features"],
                       "threshold_source": "validation_calibration" if args.mode == "calibrate" else
                       args.calibration or "keras_training_config"})
        if args.compare_keras:
            reference, reference_detected = trial_probabilities(
                selected_rows, make_predictor(out, None), config["features"] == "normalized")
            report["keras_comparison"] = compare_probabilities(reference, p, reference_detected, threshold)
        # This measures captured trials with a single sample, not live temporal behavior.
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
