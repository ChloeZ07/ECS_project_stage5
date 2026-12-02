"""Run Stage 5 node classification and save learning curves and test metrics."""

import argparse
from pathlib import Path
import re
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = PROJECT_ROOT / "result" / "stage_5_result"
SEED = 2
SETTINGS = {
    # Each tuple is (hidden dimension, epochs, decay, feature neighbors, feature mix, smoothing).
    "cora": (32, 60, 0.0001, 4, 0.2, 0.0),
    "citeseer": (16, 200, 0.0005, 8, 0.2, 0.9),
    "pubmed": (32, 200, 0.0005, 0, 0.0, 0.0),
}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from local_code.stage_4_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_4_code.Plot_Learning_Curve import plot_learning_curve
from local_code.stage_4_code.Result_Saver import Result_Saver
from local_code.stage_4_code.Setting_Train_Test import Setting_Train_Test
from local_code.stage_5_code.Dataset_Loader_Node_Classification import (
    Dataset_Loader, TEST_PER_CLASS,
)
from local_code.stage_5_code.Method_GCN import Method_GCN


def parse_args(default_dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("all", *TEST_PER_CLASS), default=default_dataset)
    parser.add_argument(
        "--data", type=Path, default=PROJECT_ROOT / "data" / "stage_5_data",
        help="Path to the extracted stage_5_data folder or the course ZIP.",
    )
    parser.add_argument("--run-name", default="baseline")
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--hidden-dim", type=int)
    args = parser.parse_args()
    if not args.data.exists():
        parser.error(f"dataset path does not exist: {args.data}; pass the course ZIP with --data")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.run_name):
        parser.error("--run-name must use letters, numbers, underscores or hyphens")
    if args.layers < 2 or (args.hidden_dim is not None and args.hidden_dim < 1):
        parser.error("use at least two layers and a positive hidden dimension")
    return args


def run_dataset(name, args):
    # Object initialization follows the Stage 4 experiment scripts.
    data_obj = Dataset_Loader(name, "citation network", seed=SEED)
    data_obj.dataset_source_folder_path = args.data

    method_obj = Method_GCN("GCN node classification", "")
    hidden, epochs, decay, neighbors, mix, smoothing = SETTINGS[name]
    method_obj.seed = SEED
    method_obj.num_layers = args.layers
    method_obj.hidden_dim = args.hidden_dim or hidden
    method_obj.dropout = 0.5
    method_obj.learning_rate = 0.01
    method_obj.weight_decay = decay
    method_obj.max_epoch = epochs
    method_obj.feature_neighbors = neighbors
    method_obj.feature_mix = mix
    method_obj.smoothing = smoothing
    method_obj.device = "cuda" if neighbors and torch.cuda.is_available() else "cpu"

    prefix = RESULT_DIR / f"{name}_{args.run_name}"
    result_obj = Result_Saver("saver", "")
    result_obj.result_destination_folder_path = str(prefix) + "_"
    result_obj.result_destination_file_name = "prediction_result"
    setting_obj = Setting_Train_Test("stratified node train/test", "")
    evaluate_obj = Evaluate_Metrics("accuracy, precision, recall, F1 score", "")

    setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.print_setup_summary()
    scores = setting_obj.load_run_save_evaluate()

    plot_learning_curve(
        method_obj.history, f"{prefix}_learning_curve.png",
        title=f"{name.capitalize()} GCN ({args.layers} layers, hidden={method_obj.hidden_dim})",
    )
    train_size = len(result_obj.data["train_node_ids"])
    test_size = len(result_obj.data["test_node_ids"])
    with open(f"{prefix}_metrics.txt", "w", encoding="utf-8") as out:
        out.write(f"{name}: {train_size} train nodes, {test_size} test nodes\n")
        out.write(f"Run: {args.run_name}, seed={SEED}, device={method_obj.device}\n")
        out.write(
            f"Layers={args.layers}, hidden_dim={method_obj.hidden_dim}, dropout={method_obj.dropout}, "
            f"learning_rate={method_obj.learning_rate}, weight_decay={method_obj.weight_decay}, "
            f"epochs={method_obj.max_epoch}\n"
        )
        if neighbors:
            out.write(f"Row-normalized features, feature neighbors={neighbors}, feature graph weight={mix}, "
                      f"prediction smoothing={smoothing}\n")
        out.write(
            f"Training loss: {method_obj.history['train_loss'][0]:.6f} (first epoch), "
            f"{method_obj.history['train_loss'][-1]:.6f} (last epoch)\n\n"
        )
        for metric, score in scores.items():
            out.write(f"{metric:<20} {score:.6f}\n")

    print(f"{name} test results ({test_size} nodes)")
    for metric, score in scores.items():
        print(f"{metric:<20} {score:.4f}")


def main(default_dataset="all"):
    args = parse_args(default_dataset)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    dataset_names = TEST_PER_CLASS if args.dataset == "all" else (args.dataset,)
    for name in dataset_names:
        run_dataset(name, args)


if __name__ == "__main__":
    main()
