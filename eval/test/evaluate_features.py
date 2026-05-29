from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


SLICE = "test"
SPLIT_SEED = 251118424


def artifact_name(path: Path) -> str:
    parent = path.parent.name if path.name == "features.npz" else path.stem
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", parent).strip("_")
    return f"_{name or 'method'}"


def discover_feature_files(root: Path) -> tuple[list[str], list[str]]:
    pairs: list[tuple[str, str]] = []
    for path in sorted(root.glob("*/features.npz")):
        pairs.append((str(path), artifact_name(path)))
    return [p for p, _ in pairs], [n for _, n in pairs]


def held_out_test_half(labels: np.ndarray, splits: np.ndarray) -> np.ndarray:
    test_indices = np.flatnonzero(splits == "test")
    rng = np.random.default_rng(SPLIT_SEED)
    selected: list[np.ndarray] = []
    for label in sorted(np.unique(labels[test_indices]).tolist()):
        class_indices = test_indices[labels[test_indices] == label]
        shuffled = class_indices.copy()
        rng.shuffle(shuffled)
        cutoff = (len(shuffled) + 1) // 2
        selected.append(np.sort(shuffled[cutoff:]))
    if not selected:
        raise ValueError("feature artifact has no examples with splits == 'test'")
    held_out = np.sort(np.concatenate(selected))
    if len(held_out) == 0:
        raise ValueError("held-out test slice is empty")
    return held_out


def worst_class_accuracy_percent(labels: np.ndarray, pred: np.ndarray) -> float:
    per_class = []
    for label in np.unique(labels):
        mask = labels == label
        per_class.append(float(np.mean(pred[mask] == labels[mask]) * 100.0))
    return float(min(per_class)) if per_class else 0.0


def train_score_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    scores = json.loads(path.read_text())
    names: set[str] = set()
    for experiment in scores.get("experiments", {}).values():
        names.update(experiment.get("results", {}).keys())
    return names


def train_manifest(path: Path) -> tuple[list[str], list[str]]:
    if not path.exists():
        return [], []
    manifest = json.loads(path.read_text())
    artifacts = manifest.get("artifacts", [])
    features = [entry["features"] for entry in artifacts]
    names = [entry["name"] for entry in artifacts]
    return features, names


def write_manifest(path: Path, features: list[str], names: list[str]) -> None:
    manifest = {
        "slice": SLICE,
        "artifacts": [
            {"name": name, "features": str(Path(feature))}
            for name, feature in zip(names, features)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def evaluate_feature_file(path: Path) -> dict[str, float]:
    with np.load(path, allow_pickle=False) as data:
        x = data["features"]
        y = data["labels"]
        splits = data["splits"]
        metadata = json.loads(str(data["metadata"])) if "metadata" in data.files else {}

    train_indices = splits == "train"
    eval_indices = held_out_test_half(y, splits)
    clf = make_pipeline(
        StandardScaler(),
        LinearSVC(C=1.0, dual="auto", max_iter=10000, random_state=0),
    )
    clf.fit(x[train_indices], y[train_indices])
    pred = clf.predict(x[eval_indices])
    accuracy = float(accuracy_score(y[eval_indices], pred) * 100.0)
    balanced_accuracy = float(balanced_accuracy_score(y[eval_indices], pred) * 100.0)
    worst_class_accuracy = worst_class_accuracy_percent(y[eval_indices], pred)
    return {
        "accuracy_percent": accuracy,
        "balanced_accuracy_percent": balanced_accuracy,
        "worst_class_accuracy_percent": worst_class_accuracy,
        "pretrain_params_M": float(metadata.get("pretrain_params_M", 0.0)),
        "trainable_params_m": float(metadata.get("pretrain_params_M", 0.0)),
        "point_encoder_params_m": float(
            metadata.get("point_encoder_params_M", metadata.get("pretrain_params_M", 0.0))
        ),
        "saturation_epoch": float(metadata.get("epochs", 0.0)),
        "target_cache_used": float(metadata.get("target_cache_used", 0.0)),
        "final_pretrain_loss": float(metadata.get("final_pretrain_loss", 0.0)),
        "slice_size": float(len(eval_indices)),
    }


def require_train_methods(
    features: list[str], names: list[str], required_names: set[str]
) -> tuple[list[str], list[str]]:
    if not required_names:
        return features, names
    feature_by_name = dict(zip(names, features))
    missing = sorted(required_names - set(feature_by_name))
    if missing:
        raise SystemExit(
            "Test evaluation must score every method in scoring/scores_train.json; "
            f"missing feature artifacts for: {missing}"
        )
    selected_names = [name for name in names if name in required_names]
    selected_features = [feature_by_name[name] for name in selected_names]
    return selected_features, selected_names


def build_scores(features: list[str], names: list[str]) -> dict:
    if len(features) != len(names):
        raise SystemExit("--features and --names must have the same length")
    if len(set(names)) != len(names):
        raise SystemExit(f"method names must be unique after discovery: {names}")

    results = {}
    for name, feat in zip(names, features):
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
        if "crossjepa" not in name:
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
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", nargs="+")
    parser.add_argument("--names", nargs="+")
    parser.add_argument("--artifact-root", default="checkpoints")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--train-manifest", default="scoring/scores_train_artifacts.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--manifest", default="scoring/scores_test_artifacts.json")
    args = parser.parse_args()

    if args.features:
        features = args.features
        names = args.names if args.names else [artifact_name(Path(p)) for p in features]
    else:
        features, names = train_manifest(Path(args.train_manifest))
        if not features:
            features, names = discover_feature_files(Path(args.artifact_root))
    if not features:
        raise SystemExit("No feature artifacts found. Run scripts/method.sh or pass a feature .npz path.")

    required_names = train_score_names(Path(args.train_scores))
    features, names = require_train_methods(features, names, required_names)
    scores = build_scores(features, names)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(scores, indent=2) + "\n")
    write_manifest(Path(args.manifest), features, names)
    print(json.dumps({"slice": SLICE, **scores}, indent=2), flush=True)


if __name__ == "__main__":
    main()
