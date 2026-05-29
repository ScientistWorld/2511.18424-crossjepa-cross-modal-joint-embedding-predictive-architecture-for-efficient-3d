from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def evaluate_feature_file(path: Path) -> dict[str, float]:
    with np.load(path, allow_pickle=False) as data:
        x = data["features"]
        y = data["labels"]
        splits = data["splits"]
        metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}
    train = splits == "train"
    test = splits == "test"
    clf = make_pipeline(StandardScaler(), LinearSVC(C=1.0, dual="auto", max_iter=10000, random_state=0))
    clf.fit(x[train], y[train])
    pred = clf.predict(x[test])
    labels = np.unique(y[test])
    class_acc = []
    for label in labels:
        mask = y[test] == label
        class_acc.append(accuracy_score(y[test][mask], pred[mask]))
    return {
        "accuracy_percent": float(accuracy_score(y[test], pred) * 100.0),
        "balanced_accuracy_percent": float(balanced_accuracy_score(y[test], pred) * 100.0),
        "worst_class_accuracy_percent": float(np.min(class_acc) * 100.0),
        "pretrain_params_M": float(metadata.get("pretrain_params_M", 0.0)),
        "trainable_params_m": float(metadata.get("pretrain_params_M", 0.0)),
        "point_encoder_params_m": float(metadata.get("point_encoder_params_M", metadata.get("pretrain_params_M", 0.0))),
        "saturation_epoch": float(metadata.get("epochs", 0.0)),
        "target_cache_used": float(metadata.get("target_cache_used", 0.0)),
        "final_pretrain_loss": float(metadata.get("final_pretrain_loss", 0.0)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", nargs="+", required=True)
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--output", default="scoring/scores.json")
    args = p.parse_args()
    if len(args.features) != len(args.names):
        raise SystemExit("--features and --names must have the same length")
    results = {}
    for name, feat in zip(args.names, args.features):
        results[name] = evaluate_feature_file(Path(feat))
    main_results = {
        name: {
            "accuracy_percent": vals["accuracy_percent"],
            "balanced_accuracy_percent": vals["balanced_accuracy_percent"],
            "worst_class_accuracy_percent": vals["worst_class_accuracy_percent"],
            "trainable_params_m": vals["trainable_params_m"],
            "saturation_epoch": vals["saturation_epoch"],
        }
        for name, vals in results.items()
    }
    eff_results = {}
    for name, vals in results.items():
        if vals["trainable_params_m"] <= 0:
            continue
        eff_results[name] = {
            "trainable_params_m": vals["trainable_params_m"],
            "point_encoder_params_m": vals["point_encoder_params_m"],
            "saturation_epoch": vals["saturation_epoch"],
            "modelnet40_accuracy_percent": vals["accuracy_percent"],
            "modelnet40_balanced_accuracy_percent": vals["balanced_accuracy_percent"],
        }
    scores = {"experiments": {"modelnet40_linear_eval": {"results": main_results}}}
    if eff_results:
        scores["experiments"]["pretraining_efficiency"] = {"results": eff_results}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == "__main__":
    main()
