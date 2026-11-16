"""External A-League inputs and reference labels, sampled at 5 Hz."""
import csv
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np

REV = "4340d274572876239c154c90bc507a9b3250a656"
TRAIN = ("1874553", "1886347")
VALID = ("1899585", "1925299")
TEST = ("1927964", "1953632", "1959846")


def get_files(directory, match):
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for ext, suffix, host in [
        ("json", "match.json", "https://raw.githubusercontent.com"),
        ("csv", "phases_of_play.csv", "https://raw.githubusercontent.com"),
        ("jsonl", "tracking_extrapolated.jsonl", "https://media.githubusercontent.com/media")]:
        dest = directory / f"{match}.{ext}"
        if not dest.is_file():
            url = f"{host}/SkillCorner/opendata/{REV}/data/matches/{match}/{match}_{suffix}"
            tmp = dest.with_suffix(".download")
            urlretrieve(url, tmp)
            tmp.replace(dest)
        files.append(dest)
    return files


def read_broadcast(directory, match):
    meta_path, phase_path, positions = get_files(Path(directory), match)
    meta = json.loads(meta_path.read_text())
    side_ids = [meta["home_team"]["id"], meta["away_team"]["id"]]
    players = meta["players"]
    slots = {p["id"]: i for i, p in enumerate(players)}
    teams = np.array([side_ids.index(p["team_id"]) for p in players])
    pitch = (meta["pitch_length"], meta["pitch_width"])
    periods = [p for p in meta["match_periods"] if p["period"] in (1, 2)]
    n = max(p["end_frame"] for p in periods)//2+1
    ball = np.full((n, 2), np.nan, np.float32)
    xy = np.full((n, len(players), 2), np.nan, np.float32)
    # Phase labels cover ownership through passes; use tracking possession in gaps.
    labels = np.full(n, 2, np.int8)
    present = np.zeros(n, bool)
    with positions.open() as f:
        for line in f:
            r = json.loads(line)
            if r["frame"] % 2 or r["period"] not in (1, 2):
                continue
            i = r["frame"]//2
            if i >= n:
                continue
            present[i] = True
            b = r["ball_data"]
            if b["is_detected"]:
                ball[i] = b["x"], b["y"]
            for p in r["player_data"]:
                if p["is_detected"] and p["player_id"] in slots:
                    xy[i, slots[p["player_id"]]] = p["x"], p["y"]
            labels[i] = {"home team": 0, "away team": 1}.get(r["possession"]["group"], 2)
    with phase_path.open() as f:
        for phase in csv.DictReader(f):
            lo, hi = int(phase["frame_start"]), int(phase["frame_end"])
            labels[(lo+1)//2:hi//2+1] = side_ids.index(int(phase["team_in_possession_id"]))
    labels[~present] = 3
    for p in periods:
        cut = slice((p["start_frame"]+1)//2, p["end_frame"]//2+1)
        yield ball[cut], xy[cut], teams, pitch, labels[cut]
