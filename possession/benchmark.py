"""Evaluate the frozen model and baseline on held-out external matches."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from features import tree_scores
from train_external import ADDITIONAL_TEST, MATCHES, evaluate, examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.metrics_dir.resolve()))
    import possession_metrics as metrics
    model_dir = Path(__file__).resolve().parent/"model"
    with np.load(model_dir/"trees.npz") as archive:
        model = dict(archive)
    selection = json.loads((model_dir/"external_results.json").read_text())
    window = selection["selected_baseline_window"]
    penalty = selection["selected_penalty"]
    per_game = {}
    for match in MATCHES[3:] + ADDITIONAL_TEST:
        samples = list(examples(args.data, match, False))
        scores = [tree_scores(model, x) for _, x, _ in samples]
        per_game[match] = {
            "model": evaluate(samples, scores, [penalty], metrics, True)[penalty],
            "nearest": evaluate(samples, scores, [window], metrics, False)[window]}
    mean = {method: {v: np.mean([row[method][v] for row in per_game.values()], axis=0).tolist()
                     for v in ("clean", "occluded")} for method in ("model", "nearest")}
    args.out.write_text(json.dumps({"metrics": ["spellF1","macroF1"], "by_match": per_game,
                                    "mean": mean}, indent=2)+"\n")
    print(json.dumps(mean))


if __name__ == "__main__":
    main()
