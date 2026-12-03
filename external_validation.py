"""Run independent-cohort validation with the selected saved checkpoints.

The pretrained H-MAT/DHG-Fuse checkpoints require all three omics views and
the exact feature dimensions used during training.  This runner therefore
audits every cohort and evaluates only cohorts whose external CSV files are
strictly checkpoint-compatible.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from models import init_model_dict
from train_test import cuda, struct_heter_graph, test_epoch


ROOT = Path(__file__).resolve().parent
EXTERNAL_DIR = ROOT / "independent_validation_csv"
MODEL_DIR = ROOT / "model"
COHORTS = {
    "BRCA": {
        "num_class": 5,
        "adj_cfg": [50, 0.2],
        "dim_he": [400, 300, 200],
        "views": [1, 3],
        "checkpoint": "dual_omics_best",
        "files": {1: "1_mRNA.csv", 3: "3_miRNA.csv"},
    },
    "COADREAD": {
        "num_class": 4,
        "adj_cfg": [6, 0.5],
        "dim_he": [400, 300, 200],
        "views": [1, 3],
        "checkpoint": "dual_omics_best",
        "files": {1: "1_mRNA.csv", 3: "3_miRNA.csv"},
    },
    "STAD": {
        "num_class": 4,
        "adj_cfg": [6, 0.4],
        "dim_he": [300, 200, 200],
        "views": [1, 2, 3],
        "checkpoint": "1",
        "files": {1: "1_mRNA.csv", 2: "2_methylation.csv", 3: "3_miRNA.csv"},
    },
    "UCEC": {
        "num_class": 3,
        "adj_cfg": [8, 0.5],
        "dim_he": [300, 200, 200],
        "views": [1, 2, 3],
        "checkpoint": "1",
        "files": {1: "1_mRNA.csv", 2: "2_methylation.csv", 3: "3_miRNA.csv"},
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_matrix(path: Path) -> np.ndarray:
    matrix = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return matrix


def load_labels(path: Path) -> np.ndarray:
    labels = np.loadtxt(path, delimiter=",").astype(np.int64)
    return np.atleast_1d(labels)


def load_active_training_matrix(cohort: str, view: int) -> np.ndarray:
    """Load a training view in the exact feature order expected by its checkpoint."""
    matrix = load_matrix(ROOT / cohort / f"{view}_tr.csv")
    if cohort != "COADREAD":
        return matrix

    omics = "mRNA" if view == 1 else "miRNA"
    order_path = MODEL_DIR / cohort / "dual_omics_best" / f"view_{view}_{omics}_feature_order.csv"
    with order_path.open("r", newline="", encoding="utf-8-sig") as handle:
        order_reader = csv.DictReader(handle)
        desired_names = [row["feature"] for row in order_reader]
    with (ROOT / cohort / f"{view}_featname.csv").open("r", encoding="utf-8-sig") as handle:
        original_names = [line.strip() for line in handle if line.strip()]
    index_by_name = {name: index for index, name in enumerate(original_names)}
    missing = [name for name in desired_names if name not in index_by_name]
    if missing:
        raise ValueError(f"COADREAD view {view}: {len(missing)} saved features absent from training")
    return matrix[:, [index_by_name[name] for name in desired_names]]


def audit_cohort(cohort: str) -> dict:
    cfg = COHORTS[cohort]
    train_dims = []
    external_dims = []
    missing_files = []

    for view in cfg["views"]:
        train_path = ROOT / cohort / f"{view}_tr.csv"
        external_path = EXTERNAL_DIR / cohort / cfg["files"][view]
        if not train_path.exists():
            missing_files.append(str(train_path.relative_to(ROOT)))
            train_dims.append(None)
        else:
            train_dims.append(load_active_training_matrix(cohort, view).shape[1])
        if not external_path.exists():
            missing_files.append(str(external_path.relative_to(ROOT)))
            external_dims.append(None)
        else:
            external_dims.append(load_matrix(external_path).shape[1])

    label_path = EXTERNAL_DIR / cohort / "labels.csv"
    if not label_path.exists():
        missing_files.append(str(label_path.relative_to(ROOT)))

    reasons = []
    if missing_files:
        reasons.append("missing required files: " + "; ".join(missing_files))
    for view, train_dim, external_dim in zip(cfg["views"], train_dims, external_dims):
        if train_dim is not None and external_dim is not None and train_dim != external_dim:
            reasons.append(
                f"view {view} feature mismatch: training={train_dim}, external={external_dim}"
            )

    if label_path.exists():
        labels = load_labels(label_path)
        invalid = sorted(set(labels.tolist()) - set(range(cfg["num_class"])))
        if invalid:
            reasons.append(f"labels outside 0..{cfg['num_class'] - 1}: {invalid}")

    return {
        "cohort": cohort,
        "status": "compatible" if not reasons else "skipped",
        "train_feature_dims": train_dims,
        "external_feature_dims": external_dims,
        "reason": " | ".join(reasons),
    }


def prepare_external_data(cohort: str):
    train_arrays = []
    combined_tensors = []

    cfg = COHORTS[cohort]
    for view in cfg["views"]:
        train = load_active_training_matrix(cohort, view)
        external_path = EXTERNAL_DIR / cohort / cfg["files"][view]
        external = load_matrix(external_path)
        train_arrays.append(train)
        combined_tensors.append(torch.from_numpy(np.concatenate([train, external], axis=0)))

    if cuda:
        combined_tensors = [tensor.cuda() for tensor in combined_tensors]
    train_tensors = [torch.from_numpy(array).cuda() if cuda else torch.from_numpy(array) for array in train_arrays]

    num_train = train_arrays[0].shape[0]
    num_external = combined_tensors[0].shape[0] - num_train
    indices = {
        "tr": list(range(num_train)),
        "te": list(range(num_train, num_train + num_external)),
    }
    labels = load_labels(EXTERNAL_DIR / cohort / "labels.csv")
    if labels.shape[0] != num_external:
        raise ValueError(
            f"{cohort}: label count {labels.shape[0]} != external sample count {num_external}"
        )
    return train_tensors, combined_tensors, indices, labels


def load_first_checkpoint(cohort: str, train_tensors: list[torch.Tensor]):
    cfg = COHORTS[cohort]
    dim_list = [tensor.shape[1] for tensor in train_tensors]
    dim_gen_list = [tensor.shape[0] for tensor in train_tensors]
    models = init_model_dict(
        num_view=len(cfg["views"]),
        num_class=cfg["num_class"],
        dim_list=dim_list,
        dim_gen_list=dim_gen_list,
        dim_he_list=cfg["dim_he"],
        model_dopout=0.5,
        num_heads=4,
    )
    checkpoint_dir = MODEL_DIR / cohort / cfg["checkpoint"]
    device = torch.device("cuda:0" if cuda else "cpu")
    for module_name, module in models.items():
        checkpoint = checkpoint_dir / f"{cohort}_{module_name}.pth"
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        state = torch.load(checkpoint, map_location=device)
        module.load_state_dict(state)
        module.to(device)
    return models


def calculate_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    predictions = probabilities.argmax(axis=1)
    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "f1_weighted": f1_score(labels, predictions, average="weighted", zero_division=0),
        "f1_macro": f1_score(labels, predictions, average="macro", zero_division=0),
    }
    try:
        metrics["auc_ovr_weighted"] = roc_auc_score(
            labels, probabilities, multi_class="ovr", average="weighted"
        )
        metrics["auc_ovr_macro"] = roc_auc_score(
            labels, probabilities, multi_class="ovr", average="macro"
        )
    except ValueError:
        metrics["auc_ovr_weighted"] = float("nan")
        metrics["auc_ovr_macro"] = float("nan")
    return metrics


def run_once(cohort: str, seed: int):
    set_seed(seed)
    cfg = COHORTS[cohort]
    train_tensors, combined_tensors, indices, labels = prepare_external_data(cohort)
    _, external_graphs = struct_heter_graph(
        train_tensors, combined_tensors, indices, cfg["adj_cfg"]
    )
    models = load_first_checkpoint(cohort, train_tensors)
    probabilities = test_epoch(combined_tensors, external_graphs, indices["te"], models)
    metrics = calculate_metrics(labels, probabilities)
    predictions = probabilities.argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, labels=list(range(cfg["num_class"])))
    del models, external_graphs, train_tensors, combined_tensors
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return labels, probabilities, predictions, metrics, matrix


def run_and_print(cohort: str, seed: int = 20261130) -> dict:
    audit = audit_cohort(cohort)
    if audit["status"] != "compatible":
        raise ValueError(f"{cohort}: {audit['reason']}")
    labels, probabilities, predictions, metrics, matrix = run_once(cohort, seed)
    print(f"Dataset: {cohort}")
    print("Cohort: independent")
    print(f"Sample count: {labels.shape[0]}")
    print(f"Test ACC: {metrics['accuracy']:.6f}")
    print(f"Test F1 weighted: {metrics['f1_weighted']:.6f}")
    print(f"Test F1 macro: {metrics['f1_macro']:.6f}")
    print(f"Test AUC OVR weighted: {metrics['auc_ovr_weighted']:.6f}")
    print(f"Test AUC OVR macro: {metrics['auc_ovr_macro']:.6f}")
    print("Confusion matrix:")
    print(matrix)
    return {
        "labels": labels,
        "probabilities": probabilities,
        "predictions": predictions,
        "metrics": metrics,
        "confusion_matrix": matrix,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=list(COHORTS), choices=list(COHORTS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()
    if args.repeats < 1:
        raise ValueError("--repeats must be at least 1")

    audits = [audit_cohort(cohort) for cohort in COHORTS]
    compatible = {item["cohort"] for item in audits if item["status"] == "compatible"}

    for cohort in args.datasets:
        if cohort not in compatible:
            reason = next(item["reason"] for item in audits if item["cohort"] == cohort)
            print(f"SKIP {cohort}: {reason}", flush=True)
            continue

        for repeat in range(1, args.repeats + 1):
            seed = args.seed + repeat - 1
            print(f"RUN {cohort} repeat={repeat}/{args.repeats} seed={seed}", flush=True)
            run_and_print(cohort, seed)


if __name__ == "__main__":
    main()
