"""Train and evaluate using four external DFL matches only (CC BY 4.0)."""
import argparse
import json
import sys
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from lxml import etree
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from features import corrupt, decode, export_trees, geometry, tree_scores

MATCHES = ("J03WMX", "J03WN1", "J03WOH", "J03WOY")
ADDITIONAL_TEST = ("J03WPY", "J03WQQ", "J03WR9")
MIRROR = "https://huggingface.co/datasets/pysport/idsse-data/resolve/a715a38dfbaf5f58e431727c2b78d174101a703c"


def read_match(directory, match):
    competition = "000001" if match in MATCHES[:2] else "000002"
    base = f"DFL-COM-{competition}_DFL-MAT-{match}.xml"
    for suffix, prefix in ((".xml", "DFL_04_03_positions_raw_observed"), (".meta.xml", "DFL_02_01_matchinformation")):
        dest = directory / (match + suffix)
        if not dest.exists():
            partial = dest.with_suffix(".part")
            urlretrieve(f"{MIRROR}/{prefix}_{base}?download=true", partial)
            partial.replace(dest)
    meta = etree.parse(str(directory / (match + ".meta.xml")))
    general = meta.find(".//General")
    team_ids = [general.get("HomeTeamId"), general.get("GuestTeamId")]
    env = meta.find(".//Environment")
    pitch = [float(env.get(k)) for k in ("PitchX", "PitchY")]
    halves = {"firstHalf": {}, "secondHalf": {}}
    for _, block in etree.iterparse(str(directory / (match+".xml")), events=("end",), tag="FrameSet"):
        half = halves.get(block.get("GameSection"))
        team = block.get("TeamId")
        if half is not None and team in [*team_ids, "BALL"]:
            samples = []
            for rec in block.iterchildren("Frame"):
                frame = int(rec.get("N"))
                if frame % 5:
                    continue
                label = 3
                if team == "BALL":
                    if rec.get("BallStatus") == "0":
                        label = 2
                    elif rec.get("BallStatus") == "1":
                        label = {"1": 0, "2": 1}.get(rec.get("BallPossession"), 3)
                samples.append((frame//5, float(rec.get("X")), float(rec.get("Y")), label))
            if samples:
                half.setdefault((team, block.get("PersonId")), []).extend(samples)
        block.clear()
        while block.getprevious() is not None:
            del block.getparent()[0]
    for half in halves.values():
        ball_rows = np.asarray(next(rows for (team, _), rows in half.items() if team == "BALL"))
        start, end = int(ball_rows[:, 0].min()), int(ball_rows[:, 0].max())
        people = [(team, rows) for (team, _), rows in half.items() if team != "BALL"]
        players = np.full((end-start+1, len(people), 2), np.nan, np.float32)
        teams = np.asarray([team_ids.index(team) for team, _ in people])
        for slot, (_, rows) in enumerate(people):
            rows = np.asarray(rows)
            rows = rows[(rows[:, 0] >= start) & (rows[:, 0] <= end)]
            players[rows[:, 0].astype(int)-start, slot] = rows[:, 1:3]
        ball = np.full((len(players), 2), np.nan, np.float32)
        y = np.full(len(players), 3, np.int8)
        ix = ball_rows[:, 0].astype(int)-start
        ball[ix], y[ix] = ball_rows[:, 1:3], ball_rows[:, 3]
        yield ball, players, teams, pitch, y


def examples(directory, match, train):
    rng = np.random.default_rng(2027 + (MATCHES + ADDITIONAL_TEST).index(match))
    for ball, players, teams, pitch, y in read_match(directory, match):
        for view in ("clean", "occluded"):
            b, p = (ball, players) if view == "clean" else corrupt(ball, players, rng)
            x = geometry(b, p, teams, pitch)
            yield view, x, y
            if train:
                yield view, geometry(b, p, 1-teams, pitch), np.choose(y, [1, 0, 2, 3])


def baseline(x, window):
    d = x[:, [0, 2]]
    raw = np.where(np.isfinite(d).any(1), np.nan_to_num(d, nan=np.inf).argmin(1), 2)
    return uniform_filter1d(np.eye(3)[raw], window, axis=0, mode="nearest").argmax(1)


def evaluate(samples, scores, choices, metrics, learned):
    result = {}
    for choice in choices:
        by_view = {}
        for (view, x, y), logits in zip(samples, scores):
            pred = decode(logits, choice) if learned else baseline(x, choice)
            spell = metrics.spell_scores(y, pred, metrics.valid_runs(y))["mean_f1"]
            macro = metrics.macro_f1(metrics.scored_confusion(metrics.confusion(y, pred)))
            by_view.setdefault(view, []).append((spell, macro))
        result[choice] = {view: np.mean(rows, axis=0).tolist() for view, rows in by_view.items()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True, help="Official evaluation directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.metrics_dir.resolve()))
    import possession_metrics as metrics
    args.data.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    train = [entry for match in MATCHES[:2] for entry in examples(args.data, match, True)]
    x = np.concatenate([features[y < 3] for _, features, y in train])
    y = np.concatenate([y[y < 3] for _, _, y in train])
    with threadpool_limits(limits=3):
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=23, min_samples_leaf=75,
                                               learning_rate=.10, l2_regularization=2, random_state=27,
                                               early_stopping=False).fit(x, y)
        export_trees(model, args.out / "trees.npz")
        with np.load(args.out / "trees.npz") as archive:
            params = dict(archive)
        assert np.allclose(tree_scores(params, x[::101]), model.decision_function(x[::101]))
    validation = list(examples(args.data, MATCHES[2], False))
    scores = [tree_scores(params, x) for _, x, _ in validation]
    valid = evaluate(validation, scores, [1, 3, 6, 10, 16, 24], metrics, True)
    base = evaluate(validation, scores, [1, 5, 11, 21], metrics, False)
    def winner(grid):
        return max(grid, key=lambda k: np.mean([v[0] for v in grid[k].values()]))
    penalty, window = winner(valid), winner(base)
    (args.out/"decoder.json").write_text(json.dumps({"penalty": penalty})+"\n")
    test = list(examples(args.data, MATCHES[3], False))
    scores = [tree_scores(params, x) for _, x, _ in test]
    report = {"training": MATCHES[:2], "validation": MATCHES[2], "test": MATCHES[3],
              "metrics": ["spellF1", "macroF1"], "aggregation": "unweighted mean of halves at 5 Hz",
              "validation_model": valid, "validation_nearest": base, "selected_penalty": penalty,
              "selected_baseline_window": window, "test_model": evaluate(test, scores, [penalty], metrics, True)[penalty],
              "test_nearest": evaluate(test, scores, [window], metrics, False)[window]}
    (args.out/"external_results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k: report[k] for k in ("selected_penalty","test_model","test_nearest")}))


if __name__ == "__main__":
    main()
