"""Generate the challenge CSV locally from tactical tracking and external weights."""
import argparse
import csv
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from features import decode, geometry, tree_scores
from temporal import load_temporal, temporal_scores
import torch

# Published tactical frame contract from the organizer's games.py, inclusive.
FRAMES = 199319
HALVES = ((11185, 90651), (110808, 190197))
PITCH = np.array([105.3, 68.0])


def point(group):
    pair = group.split(",", 2)[:2]
    if len(pair) != 2 or "N" in pair:
        return np.nan, np.nan
    return float(pair[0]), float(pair[1])


def tracking(meta_path, raw_path):
    root = ET.parse(meta_path)
    sides = [team.get("id") for team in root.iter("Team")]
    if len(sides) != 2:
        raise ValueError("Expected two tactical teams")
    teams = np.array([sides.index(player.get("teamId")) for player in root.iter("Player")])
    n = (FRAMES+4)//5
    players = np.full((n, len(teams), 2), np.nan, np.float32)
    ball = np.full((n, 2), np.nan, np.float32)
    count = 0
    with raw_path.open() as handle:
        for count, line in enumerate(handle, start=1):
            number, people, tracked_ball = line.rstrip().split(":")
            if int(number) != count or count > FRAMES:
                raise ValueError("Tracking must use the contiguous tactical timeline")
            if (count-1) % 5:
                continue
            i = (count-1)//5
            ball[i] = point(tracked_ball)
            for slot, group in enumerate(people.split(";")[:len(teams)]):
                players[i, slot] = point(group)
    if count != FRAMES:
        raise ValueError("Incomplete tactical tracking file")
    return (ball-.5)*PITCH, (players-.5)*PITCH, teams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--tracking", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model_dir = Path(__file__).resolve().parent / "model"
    temporal_dir = model_dir.parent / "temporal_model"
    choice = json.loads((temporal_dir/"choice.json").read_text())
    mix, penalty = choice["mix"], choice["penalty"]
    torch.set_num_threads(3)
    if mix < 1:
        with np.load(model_dir/"trees.npz") as archive:
            trees = dict(archive)
    if mix > 0:
        network = load_temporal(temporal_dir/"temporal.npz")
    ball, players, teams = tracking(args.meta, args.tracking)
    labels = np.full(FRAMES, "X")
    for first, last in HALVES:
        samples = np.arange((first+4)//5, last//5+1)
        x = geometry(ball[samples], players[samples], teams, PITCH)
        scores = np.zeros((len(x),3))
        if mix < 1:
            scores += (1-mix)*tree_scores(trees,x)
        if mix > 0:
            scores += mix*temporal_scores(network,x)
        prediction = decode(scores, penalty)
        nearest = np.clip((np.arange(first, last+1)+2)//5 - samples[0], 0, len(samples)-1)
        labels[first:last+1] = np.array(list("HAD"))[prediction[nearest]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", newline="", dir=args.out.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("frame","label"))
            writer.writerows(enumerate(labels))
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, args.out)


if __name__ == "__main__":
    main()
